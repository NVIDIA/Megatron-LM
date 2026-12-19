# Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import asyncio
import copy
import gc
import hashlib
import logging
import math
import os
import random
import threading
import time
import types
import weakref
from collections import Counter, OrderedDict, deque
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import partial, wraps
from typing import Dict, List, Optional, Tuple
from unittest import mock

import msgpack
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformer_engine.pytorch.fp8 import check_fp8_support

from megatron.core import parallel_state
from megatron.core.activations import squared_relu
from megatron.core.inference.apis.async_llm import MegatronAsyncLLM
from megatron.core.inference.apis.llm import MegatronLLM
from megatron.core.inference.batch_dimensions_utils import TOKEN_ROUNDER
from megatron.core.inference.config import (
    AsyncScheduleMode,
    CudaGraphSizingDistribution,
    InferenceConfig,
    KVCacheManagementMode,
    MambaInferenceStateConfig,
    MediaPromptSpec,
    MultimodalPromptConfig,
    PrefixCachingEvictionPolicy,
)
from megatron.core.inference.contexts.dynamic_context import (
    ActiveRequestCountOverflowError,
    BlockOverflowError,
    DynamicInferenceContext,
    MaxSequenceLengthOverflowError,
    PromptPreparationError,
    RequestOverflowError,
    TokenOverflowError,
)
from megatron.core.inference.contexts.mtp_metadata import MTPForwardMode
from megatron.core.inference.disaggregation.engine import StateHandoffDynamicInferenceEngine
from megatron.core.inference.disaggregation.transfer_backends.nixl import _HAVE_NIXL
from megatron.core.inference.engines import DynamicInferenceEngine
from megatron.core.inference.engines.dynamic import coordinator as dynamic_engine_coordinator
from megatron.core.inference.engines.dynamic import multimodal as dynamic_engine_multimodal
from megatron.core.inference.engines.dynamic import requests as dynamic_engine_requests
from megatron.core.inference.engines.dynamic_engine import EngineState, RequestEntry
from megatron.core.inference.headers import Headers
from megatron.core.inference.inference_client import InferenceClient, InferenceRequestAborted
from megatron.core.inference.inference_request import (
    PREFIX_EOS_TOKEN_ID_FIELD,
    PREFIX_EXPANDED_TOKEN_COUNT_FIELD,
    PREFIX_MEDIA_COUNT_FIELD,
    RESUMED_GENERATION_FIELD,
    DynamicInferenceEventType,
    DynamicInferenceRequest,
    DynamicInferenceRequestRecord,
    DynamicVLMInferenceRequest,
    FinishedRequestRecord,
    LiveRequestSnapshot,
    OffloadedRequestPayload,
    RequestPayloadStageResult,
    RequestPromptPreparationResult,
    ResumedGeneration,
    Status,
    compute_block_hashes_batched,
    compute_media_cache_key,
    unwrap_serialized_tensors,
    update_inference_hash,
)
from megatron.core.inference.model_inference_wrappers.gpt.gpt_inference_wrapper import (
    GPTInferenceWrapper,
)
from megatron.core.inference.model_inference_wrappers.multimodal.vlm_inference_wrapper import (
    VLMInferenceWrapper,
)
from megatron.core.inference.moe.vllm_fused_moe import VllmFusedMoeBuffers
from megatron.core.inference.sampling.torch_sampling import TorchSampling
from megatron.core.inference.sampling_params import SamplingParams
from megatron.core.inference.text_generation_controllers.text_generation_controller import (
    TextGenerationController,
)
from megatron.core.inference.utils import DeferredFullGC, InferenceMode
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_local_spec,
    get_gpt_layer_local_submodules,
    get_gpt_layer_with_inference_spec,
    get_gpt_layer_with_transformer_engine_spec,
    get_gpt_mtp_block_spec,
)
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.models.multimodal.llava_model import LLaVAModel
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.ssm.gated_delta_net import HAVE_FLA
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.cuda_graphs import delete_cuda_graphs
from megatron.core.transformer.enums import AttnBackend, CudaGraphModule, InferenceCudaGraphScope
from megatron.core.transformer.mlp import MLPSubmodules
from megatron.core.transformer.spec_utils import ModuleSpec, get_submodules
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer
from megatron.core.utils import is_fa_min_version, is_te_min_version
from tests.unit_tests.inference.engines.ssm_test_helpers import (
    hybrid_mixer_kwargs,
    hybrid_stack_spec_for,
    skip_if_sequence_packing_not_available,
)
from tests.unit_tests.test_utilities import Utils, clear_nvte_env_vars

try:
    from torch_memory_saver import torch_memory_saver  # noqa: F401

    HAVE_TORCH_MEMORY_SAVER = True
except ImportError:
    HAVE_TORCH_MEMORY_SAVER = False

pytestmark = pytest.mark.single_rank


@pytest.mark.parametrize("coordinator", [None, "cooperative", "wedged"])
def test_shutdown_reaps_the_spawned_coordinator(coordinator):
    """shutdown() closes the spawned coordinator's pipe and joins it before reporting STOPPED,
    terminating one that does not exit; a rank that spawned none has nothing to reap."""
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine.requests, engine._in_custom_gc_mode = {}, False
    engine.zmq_context = mock.Mock(closed=True)
    stopped = asyncio.Event()
    engine._state_events = {EngineState.STOPPED: stopped}
    proc, pipe = mock.Mock(), mock.Mock()
    proc.is_alive.return_value = coordinator == "wedged"
    proc.join.side_effect = lambda *_: stopped.is_set() and pytest.fail("joined after STOPPED")
    if coordinator is not None:
        engine.inference_coordinator_process, engine._coordinator_pipe = proc, pipe

    asyncio.run(engine.shutdown())

    assert stopped.is_set()
    assert pipe.close.call_count == (coordinator is not None)
    joins = {None: [], "cooperative": [mock.call(10.0)], "wedged": [mock.call(10.0), mock.call()]}
    assert proc.join.call_args_list == joins[coordinator]
    assert proc.terminate.call_count == (coordinator == "wedged")


def _async_inference_mode(function):
    """Keep inference mode active while an async test coroutine executes."""

    @wraps(function)
    async def wrapped(*args, **kwargs):
        # torch.inference_mode's regular decorator exits as soon as an async
        # function returns its coroutine, before that coroutine is awaited.
        with torch.inference_mode():
            return await function(*args, **kwargs)

    return wrapped


class _ImageOnlyCapabilityWrapper:
    supports_text = True
    supports_image = True
    supports_video = False
    supports_audio = False
    validate_input_modalities = GPTInferenceWrapper.validate_input_modalities


@pytest.mark.parametrize(
    ("kwargs", "modality"),
    [
        ({"imgs": torch.ones(1)}, "image"),
        ({"imgs": torch.ones(1), "num_frames": torch.ones(1, dtype=torch.int64)}, "video"),
    ],
)
def test_add_request_rejects_unsupported_media_before_tokenization(kwargs, modality):
    engine = object.__new__(DynamicInferenceEngine)
    engine.requests = {}
    wrapper = _ImageOnlyCapabilityWrapper()
    if modality == "image":
        wrapper.supports_image = False
    engine.controller = mock.Mock(inference_wrapped_model=wrapper)

    with pytest.raises(
        ValueError, match=rf"_ImageOnlyCapabilityWrapper does not support {modality} inputs"
    ):
        engine.add_request(request_id=1, prompt=[1], **kwargs)

    engine.controller.tokenize_prompt.assert_not_called()


def test_validate_input_modalities_rejects_unsupported_audio():
    wrapper = _ImageOnlyCapabilityWrapper()

    with pytest.raises(ValueError, match="does not support audio inputs"):
        wrapper.validate_input_modalities("audio")


def _build_mock_vlm_engine(image_embeddings):
    engine = object.__new__(DynamicInferenceEngine)
    wrapper = mock.Mock()
    wrapper._forward_vision_encoder.return_value = image_embeddings
    wrapper.multimodal_prompt_config.get_spec.return_value.model_token = "<image>"
    controller = mock.Mock()
    controller.tokenizer = types.SimpleNamespace(
        convert_tokens_to_ids=mock.Mock(return_value=99), unk_token_id=None
    )
    controller.pp_group = None
    controller.inference_wrapped_model = wrapper
    engine.controller = controller
    engine.context = mock.Mock(block_size_tokens=256, enable_prefix_caching=False)
    engine.vision_embedding_cache_max_bytes = 0
    engine._vision_embedding_cache = OrderedDict()
    engine._get_cached_vision_embedding = mock.Mock(return_value=None)
    engine._cache_vision_embedding = mock.Mock()
    engine._has_deferred_image_encodes = False
    engine.waiting_request_ids = deque()
    embedding_count = image_embeddings.numel() // image_embeddings.shape[-1]
    wrapper.get_embedding_tokens_per_media_item.return_value = [[embedding_count]]
    return engine, wrapper


def _make_vision_cache_entry(
    embedding, *, modality="image", imgs=None, imgs_sizes=None, num_tiles=None
):
    if imgs is None:
        imgs = torch.empty(0)
    return dynamic_engine_multimodal._VisionCacheEntry(
        embedding=embedding,
        modality=modality,
        imgs=imgs,
        num_tiles=num_tiles,
        num_img_embeddings_per_tile=0,
        imgs_sizes=imgs_sizes,
        num_frames=None,
    )


def _call_build_vlm_request(
    engine,
    tokens,
    *,
    media_tokens_preexpanded,
    media_hash_keychain=None,
    offload_params=None,
    imgs_sizes=None,
    sampling_params=None,
    precomputed_block_hashes=None,
):
    if imgs_sizes is None:
        imgs_sizes = torch.tensor([[2, 2]])
    if sampling_params is None:
        sampling_params = SamplingParams(num_tokens_to_generate=1, termination_id=0)
    with mock.patch.object(torch.cuda, "current_device", return_value=torch.device("cpu")):
        return engine._build_vlm_request(
            request_id=1,
            prompt_str=None,
            tokens=tokens,
            sampling_params=sampling_params,
            imgs=torch.ones(1, 2, 4),
            num_tiles=None,
            num_img_embeddings_per_tile=0,
            imgs_sizes=imgs_sizes,
            media_tokens_preexpanded=media_tokens_preexpanded,
            media_hash_keychain=media_hash_keychain,
            offload_params=offload_params,
            precomputed_block_hashes=precomputed_block_hashes,
        )


@pytest.mark.parametrize(
    ("media_kwargs", "error"),
    [
        (
            {"num_frames": torch.tensor([2])},
            "Video input requires imgs, imgs_sizes, and num_frames",
        ),
        (
            {"imgs_sizes": torch.tensor([[2, 2]])},
            "Dynamic-resolution image input requires imgs and imgs_sizes",
        ),
        (
            {"imgs": torch.ones(1, 2, 4), "num_tiles": torch.tensor([1])},
            "Static-tiling image input requires imgs, num_tiles",
        ),
    ],
)
def test_build_vlm_request_rejects_incomplete_media(media_kwargs, error):
    engine, _ = _build_mock_vlm_engine(torch.ones(2, 4))
    kwargs = {
        "imgs": None,
        "num_tiles": None,
        "num_img_embeddings_per_tile": 0,
        "imgs_sizes": None,
        "num_frames": None,
    }
    kwargs.update(media_kwargs)

    with pytest.raises(ValueError, match=error):
        engine._build_vlm_request(
            request_id=1,
            prompt_str=None,
            tokens=torch.tensor([10, 20], dtype=torch.int64),
            sampling_params=SamplingParams(num_tokens_to_generate=1, termination_id=0),
            **kwargs,
        )


def test_build_vlm_request_preserves_preexpanded_tokens_and_derives_mask():
    engine, wrapper = _build_mock_vlm_engine(torch.ones(2, 4))
    tokens = torch.tensor([10, 99, 99, 20], dtype=torch.int64)
    wrapper.build_preexpanded_media_token_mask.return_value = torch.tensor(
        [-1, 0, 1, -1], dtype=torch.int64
    )

    request = _call_build_vlm_request(engine, tokens, media_tokens_preexpanded=True)

    assert torch.equal(request.prompt_tokens, tokens)
    assert request.image_token_mask.tolist() == [-1, 0, 1, -1]
    wrapper.expand_image_tokens.assert_not_called()
    engine.controller.tokenizer.convert_tokens_to_ids.assert_not_called()
    wrapper.build_preexpanded_media_token_mask.assert_called_once_with(tokens, "image")


def _run_deferred_encode(engine, request):
    """Run the encode admission deferred, as schedule_waiting_requests does before prefill."""
    engine.waiting_request_ids.append(request.request_id)
    engine.get_request = lambda request_id: request
    engine.context.max_tokens = 4096
    engine._handle_failed_request = mock.Mock()
    with mock.patch.object(torch.cuda, "current_device", return_value=torch.device("cpu")):
        engine._encode_waiting_images()


def test_build_vlm_request_fails_preexpanded_embedding_count_mismatch_at_encode():
    engine, wrapper = _build_mock_vlm_engine(torch.ones(1, 4))
    wrapper.build_preexpanded_media_token_mask.return_value = torch.tensor(
        [-1, 0, 1, -1], dtype=torch.int64
    )

    request = _call_build_vlm_request(
        engine, torch.tensor([10, 99, 99, 20], dtype=torch.int64), media_tokens_preexpanded=True
    )
    request.add_event_error_nontransient = mock.Mock()
    _run_deferred_encode(engine, request)

    (error,), _ = request.add_event_error_nontransient.call_args
    assert "2 media-token position" in str(error) and "1 embedding" in str(error)
    engine._handle_failed_request.assert_called_once_with(
        request.request_id, stage="encode its images before prefill"
    )


def test_build_vlm_request_validates_cached_embedding_count_once():
    engine, wrapper = _build_mock_vlm_engine(torch.ones(2, 4))
    engine._get_cached_vision_embedding.return_value = torch.ones(1, 4)
    wrapper.build_preexpanded_media_token_mask.return_value = torch.tensor(
        [-1, 0, 1, -1], dtype=torch.int64
    )

    with pytest.raises(ValueError, match="2 media-token position.*1 embedding"):
        _call_build_vlm_request(
            engine, torch.tensor([10, 99, 99, 20], dtype=torch.int64), media_tokens_preexpanded=True
        )

    wrapper._forward_vision_encoder.assert_not_called()


def test_build_vlm_request_keeps_compact_expansion_path():
    engine, wrapper = _build_mock_vlm_engine(torch.ones(2, 4))
    compact_tokens = torch.tensor([10, 42, 20], dtype=torch.int64)
    wrapper.expand_image_tokens.return_value = ([[10, -1, -1, 20]], [[None, 0, 1, None]])

    request = _call_build_vlm_request(engine, compact_tokens, media_tokens_preexpanded=False)

    wrapper.expand_image_tokens.assert_called_once()
    wrapper._forward_vision_encoder.assert_not_called()  # deferred to prefill scheduling
    assert request.prompt_tokens.tolist() == [10, 99, 99, 20]
    assert request.image_token_mask.tolist() == [-1, 0, 1, -1]

    _run_deferred_encode(engine, request)

    encoder_args, encoder_kwargs = wrapper._forward_vision_encoder.call_args
    assert torch.equal(encoder_args[0], torch.ones(1, 2, 4))
    assert encoder_kwargs["num_image_tiles"] is None
    assert torch.equal(encoder_kwargs["imgs_sizes"], torch.tensor([[2, 2]]))
    assert request.image_embeddings is not None
    engine._handle_failed_request.assert_not_called()


def test_build_vlm_request_stitches_expanded_multimodal_prefix():
    engine, wrapper = _build_mock_vlm_engine(torch.ones(2, 4))
    stitched_tokens = torch.tensor([10, 99, 99, 20, 7, 8, 2, 30, 40], dtype=torch.int64)
    wrapper.build_preexpanded_media_token_mask.return_value = torch.tensor(
        [-1, 0, 1, -1, -1, -1, -1], dtype=torch.int64
    )
    stitching_metadata = {
        PREFIX_EOS_TOKEN_ID_FIELD: [2],
        PREFIX_MEDIA_COUNT_FIELD: 1,
        PREFIX_EXPANDED_TOKEN_COUNT_FIELD: 7,
    }

    request = _call_build_vlm_request(
        engine, stitched_tokens, media_tokens_preexpanded=False, offload_params=stitching_metadata
    )

    assert request.prompt_tokens.tolist() == [10, 99, 99, 20, 7, 8, 2, 30, 40]
    assert request.image_token_mask.tolist() == [-1, 0, 1, -1, -1, -1, -1, -1, -1]
    assert request.media_tokens_preexpanded is True
    assert request.offload_params is None
    assert wrapper.build_preexpanded_media_token_mask.call_args.args[0].tolist() == [
        10,
        99,
        99,
        20,
        7,
        8,
        2,
    ]
    wrapper.expand_image_tokens.assert_not_called()


def test_build_vlm_request_rejects_expanded_prefix_longer_than_prompt():
    engine, _ = _build_mock_vlm_engine(torch.ones(2, 4))
    stitching_metadata = {PREFIX_MEDIA_COUNT_FIELD: 1, PREFIX_EXPANDED_TOKEN_COUNT_FIELD: 10}

    with pytest.raises(ValueError, match="exceeds the prompt length"):
        _call_build_vlm_request(
            engine,
            torch.tensor([10, 99, 99, 20], dtype=torch.int64),
            media_tokens_preexpanded=False,
            offload_params=stitching_metadata,
        )


@pytest.mark.parametrize(
    ("stitched_tokens", "imgs_sizes", "expected", "found"),
    [
        ([10, 99, 99, 20, 7, 2, 30, 99, 99], [[2, 2], [3, 3]], 1, 2),
        ([10, 99, 99, 20, 7, 2, 30, 99], [[2, 2]], 0, 1),
    ],
    ids=["preexpanded-suffix", "placeholder-without-new-media"],
)
def test_build_vlm_request_rejects_unexpected_placeholders_after_expanded_prefix(
    stitched_tokens, imgs_sizes, expected, found
):
    engine, wrapper = _build_mock_vlm_engine(torch.ones(4, 4))
    wrapper.build_preexpanded_media_token_mask.return_value = torch.tensor(
        [-1, 0, 1, -1, -1, -1], dtype=torch.int64
    )
    stitching_metadata = {PREFIX_MEDIA_COUNT_FIELD: 1, PREFIX_EXPANDED_TOKEN_COUNT_FIELD: 6}

    with pytest.raises(
        ValueError, match=rf"Expected {expected} compact media placeholder\(s\) .* found {found}"
    ):
        _call_build_vlm_request(
            engine,
            torch.tensor(stitched_tokens, dtype=torch.int64),
            media_tokens_preexpanded=False,
            offload_params=stitching_metadata,
            imgs_sizes=torch.tensor(imgs_sizes),
        )
    wrapper.expand_image_tokens.assert_not_called()


def test_expanded_prefix_metadata_reports_every_missing_preparer_field():
    with pytest.raises(ValueError) as error:
        dynamic_engine_multimodal._take_expanded_prefix_stitching_metadata(
            {PREFIX_MEDIA_COUNT_FIELD: 1}
        )

    message = str(error.value)
    assert PREFIX_EXPANDED_TOKEN_COUNT_FIELD in message
    assert "RequestPromptPreparer must be configured" in message


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        (PREFIX_EXPANDED_TOKEN_COUNT_FIELD, -1),
        (PREFIX_EXPANDED_TOKEN_COUNT_FIELD, True),
        (PREFIX_MEDIA_COUNT_FIELD, -1),
        (PREFIX_MEDIA_COUNT_FIELD, "1"),
    ],
)
def test_expanded_prefix_metadata_validates_each_field(field, bad_value):
    metadata = {PREFIX_MEDIA_COUNT_FIELD: 1, PREFIX_EXPANDED_TOKEN_COUNT_FIELD: 7}
    metadata[field] = bad_value

    with pytest.raises(ValueError, match="nonnegative integer"):
        dynamic_engine_multimodal._take_expanded_prefix_stitching_metadata(metadata)


def test_build_vlm_request_expands_only_new_suffix_media():
    engine, wrapper = _build_mock_vlm_engine(torch.ones(4, 4))
    stitched_tokens = torch.tensor([10, 99, 99, 20, 7, 8, 11, 30, 99, 40], dtype=torch.int64)
    wrapper.expand_image_tokens.return_value = ([[30, -1, -1, 40]], [[None, 0, 1, None]])
    wrapper.build_preexpanded_media_token_mask.return_value = torch.tensor(
        [-1, 0, 1, -1, -1, -1, -1], dtype=torch.int64
    )
    stitching_metadata = {PREFIX_MEDIA_COUNT_FIELD: 1, PREFIX_EXPANDED_TOKEN_COUNT_FIELD: 7}

    request = _call_build_vlm_request(
        engine,
        stitched_tokens,
        media_tokens_preexpanded=False,
        offload_params=stitching_metadata,
        imgs_sizes=torch.tensor([[2, 2], [3, 3]]),
    )

    assert request.prompt_tokens.tolist() == [10, 99, 99, 20, 7, 8, 11, 30, 99, 99, 40]
    assert request.image_token_mask.tolist() == [-1, 0, 1, -1, -1, -1, -1, -1, 2, 3, -1]
    wrapper.expand_image_tokens.assert_called_once()
    assert wrapper.expand_image_tokens.call_args.args[0] == [[30, 99, 40]]
    assert torch.equal(
        wrapper.expand_image_tokens.call_args.kwargs["imgs_sizes"], torch.tensor([[3, 3]])
    )


def test_build_vlm_request_preexpanded_stitched_prompt_is_not_expanded_again():
    engine, wrapper = _build_mock_vlm_engine(torch.ones(4, 4))
    stitched_tokens = torch.tensor([10, 99, 99, 20, 7, 8, 2, 30, 99, 99, 40], dtype=torch.int64)
    wrapper.build_preexpanded_media_token_mask.return_value = torch.tensor(
        [-1, 0, 1, -1, -1, -1, -1, -1, 2, 3, -1], dtype=torch.int64
    )
    stitching_metadata = {PREFIX_MEDIA_COUNT_FIELD: 1, PREFIX_EXPANDED_TOKEN_COUNT_FIELD: 7}

    request = _call_build_vlm_request(
        engine,
        stitched_tokens,
        media_tokens_preexpanded=True,
        offload_params=stitching_metadata,
        imgs_sizes=torch.tensor([[2, 2], [3, 3]]),
    )

    assert request.prompt_tokens.tolist() == [10, 99, 99, 20, 7, 8, 2, 30, 99, 99, 40]
    assert request.image_token_mask.tolist() == [-1, 0, 1, -1, -1, -1, -1, -1, 2, 3, -1]
    assert request.media_tokens_preexpanded is True
    wrapper.expand_image_tokens.assert_not_called()


def test_build_vlm_request_offsets_suffix_embeddings_after_multiple_prefix_media():
    engine, wrapper = _build_mock_vlm_engine(torch.ones(6, 4))
    wrapper.expand_image_tokens.return_value = ([[30, -1, -1, 40]], [[None, 0, 1, None]])
    wrapper.build_preexpanded_media_token_mask.return_value = torch.tensor(
        [-1, 0, 1, -1, 2, 3, -1, -1, -1], dtype=torch.int64
    )
    stitching_metadata = {PREFIX_MEDIA_COUNT_FIELD: 2, PREFIX_EXPANDED_TOKEN_COUNT_FIELD: 9}

    request = _call_build_vlm_request(
        engine,
        torch.tensor([10, 99, 99, 20, 99, 99, 21, 7, 2, 30, 99, 40], dtype=torch.int64),
        media_tokens_preexpanded=False,
        offload_params=stitching_metadata,
        imgs_sizes=torch.tensor([[2, 2], [3, 3], [4, 4]]),
    )

    assert request.prompt_tokens.tolist() == [10, 99, 99, 20, 99, 99, 21, 7, 2, 30, 99, 99, 40]
    assert request.image_token_mask.tolist() == [-1, 0, 1, -1, 2, 3, -1, -1, -1, -1, 4, 5, -1]
    assert torch.equal(
        wrapper.expand_image_tokens.call_args.kwargs["imgs_sizes"], torch.tensor([[4, 4]])
    )


def test_slice_suffix_video_metadata_uses_frame_offset_for_image_sizes():
    result = dynamic_engine_multimodal._slice_suffix_media_metadata(
        2,
        media_item_embedding_counts=[[2], [1], [3]],
        num_tiles=None,
        imgs_sizes=torch.tensor([[1, 1], [2, 2], [3, 3], [4, 4], [5, 5], [6, 6]]),
        num_frames=torch.tensor([2, 1, 3]),
        video_frame_indices=[[0, 1], [5], [10, 11, 12]],
        video_fps=[24.0, 30.0, 60.0],
    )

    assert result["suffix_media_count"] == 1
    assert result["media_item_embedding_counts"] == [[3]]
    assert torch.equal(result["imgs_sizes"], torch.tensor([[4, 4], [5, 5], [6, 6]]))
    assert torch.equal(result["num_frames"], torch.tensor([3]))
    assert result["video_frame_indices"] == [[10, 11, 12]]
    assert result["video_fps"] == [60.0]


def test_slice_suffix_static_tiling_metadata_uses_logical_media_count():
    result = dynamic_engine_multimodal._slice_suffix_media_metadata(
        1,
        media_item_embedding_counts=[[8], [12]],
        num_tiles=torch.tensor([2, 3]),
        imgs_sizes=None,
        num_frames=None,
        video_frame_indices=None,
        video_fps=None,
    )

    assert result["suffix_media_count"] == 1
    assert result["media_item_embedding_counts"] == [[12]]
    assert torch.equal(result["num_tiles"], torch.tensor([3]))


def test_slice_suffix_metadata_rejects_prefix_media_overcount():
    with pytest.raises(ValueError, match="prefix media count exceeds"):
        dynamic_engine_multimodal._slice_suffix_media_metadata(
            2,
            media_item_embedding_counts=[[4]],
            num_tiles=None,
            imgs_sizes=torch.tensor([[2, 2]]),
            num_frames=None,
            video_frame_indices=None,
            video_fps=None,
        )


def test_build_vlm_request_passes_temporal_video_metadata_to_expansion():
    engine, wrapper = _build_mock_vlm_engine(torch.ones(2, 4))
    wrapper.multimodal_prompt_config = MultimodalPromptConfig(
        video_spec=MediaPromptSpec(expansion_mode="temporal_patch")
    )
    wrapper.expand_image_tokens.return_value = ([[10, -1, -1, 20]], [[None, 0, 1, None]])
    frame_indices = [[0, 30]]
    fps = [30.0]

    with mock.patch.object(torch.cuda, "current_device", return_value=torch.device("cpu")):
        request = engine._build_vlm_request(
            request_id=1,
            prompt_str=None,
            tokens=torch.tensor([10, 42, 20], dtype=torch.int64),
            sampling_params=SamplingParams(num_tokens_to_generate=1, termination_id=0),
            imgs=torch.ones(1, 2, 4),
            num_tiles=None,
            num_img_embeddings_per_tile=0,
            imgs_sizes=torch.tensor([[2, 2], [2, 2]]),
            num_frames=torch.tensor([2]),
            video_frame_indices=frame_indices,
            video_fps=fps,
        )

    expansion_kwargs = wrapper.expand_image_tokens.call_args.kwargs
    assert expansion_kwargs["tokenizer"] is engine.controller.tokenizer
    assert expansion_kwargs["video_frame_indices"] is frame_indices
    assert expansion_kwargs["video_fps"] is fps
    assert request.video_frame_indices is frame_indices
    assert request.video_fps is fps


def test_build_vlm_request_preserves_adjacent_compact_media_placeholders():
    engine, wrapper = _build_mock_vlm_engine(torch.ones(2, 4))
    compact_tokens = torch.tensor([10, 42, 42, 20], dtype=torch.int64)
    # The expanded sequence is structurally ambiguous: it could also represent
    # one placeholder expanded to two positions. The admission mask is
    # therefore required for lossless multi-turn reconstruction.
    wrapper.expand_image_tokens.return_value = ([[10, -1, -1, 20]], [[None, 0, 1, None]])

    request = _call_build_vlm_request(engine, compact_tokens, media_tokens_preexpanded=False)

    assert request.prompt_tokens.tolist() == [10, 99, 99, 20]
    assert request.image_token_mask.tolist() == [-1, 0, 1, -1]


def test_build_vlm_request_enables_media_salted_prefix_caching():
    engine, wrapper = _build_mock_vlm_engine(torch.ones(2, 4))
    engine.context.enable_prefix_caching = True
    engine.context.block_size_tokens = 2
    wrapper.expand_image_tokens.return_value = ([[10, -1, -1, 20]], [[None, 0, 1, None]])

    request = _call_build_vlm_request(
        engine, torch.tensor([10, 42, 20], dtype=torch.int64), media_tokens_preexpanded=False
    )

    media_hash_keychain = (
        compute_media_cache_key(
            "image", {"imgs": torch.ones(1, 2, 4), "imgs_sizes": torch.tensor([[2, 2]])}
        ),
    )
    media_salt = {1: media_hash_keychain[0]}
    assert request.enable_prefix_caching
    assert request.block_hash_salt == media_salt
    assert request.precomputed_block_hashes == compute_block_hashes_batched(
        request.prompt_tokens, block_size=2, cache_salt=media_salt
    )


def test_build_vlm_request_reuses_client_media_cache_key():
    engine, wrapper = _build_mock_vlm_engine(torch.ones(2, 4))
    engine.context.enable_prefix_caching = True
    engine.context.block_size_tokens = 2
    wrapper.expand_image_tokens.return_value = ([[10, -1, -1, 20]], [[None, 0, 1, None]])

    with mock.patch(
        "megatron.core.inference.engines.dynamic.multimodal.compute_media_hash_keychain"
    ) as compute_key:
        request = _call_build_vlm_request(
            engine,
            torch.tensor([10, 42, 20], dtype=torch.int64),
            media_tokens_preexpanded=False,
            media_hash_keychain=("client-media-key",),
        )

    compute_key.assert_not_called()
    engine._get_cached_vision_embedding.assert_called_once_with(("client-media-key",))
    expected_salt = {1: _salted_media_hash("client-media-key")}
    assert request.block_hash_salt == expected_salt
    assert request.precomputed_block_hashes == compute_block_hashes_batched(
        request.prompt_tokens, block_size=2, cache_salt=expected_salt
    )


_POSITIONAL_SALT_BLOCK_SIZE = 4


def _salted_media_hash(media_hash, imgs_sizes=((2, 2),)):
    """The block-salt hash of a client media hash salted with its item's preprocessed sizes."""
    salted = hashlib.sha256()
    update_inference_hash(salted, media_hash)
    update_inference_hash(salted, {"imgs_sizes": torch.tensor(imgs_sizes)})
    return salted.hexdigest()


def _build_positional_salt_request(
    layout,
    media_keys,
    *,
    reported_counts=None,
    weight_epoch=0,
    enable_prefix_caching=True,
    precomputed_block_hashes=None,
    imgs_sizes=None,
):
    """Build a VLM request from a layout of ("text", n) / ("media", n) segments.

    Text tokens count up from 1 (so a shared leading layout yields shared tokens)
    and each media item expands to ``n`` embedding positions. ``reported_counts``
    overrides the per-item embedding counts the wrapper reports.
    """
    counts = [n for kind, n in layout if kind == "media"]
    engine, wrapper = _build_mock_vlm_engine(torch.ones(sum(counts), 4))
    engine.context.enable_prefix_caching = enable_prefix_caching
    engine.context.block_size_tokens = _POSITIONAL_SALT_BLOCK_SIZE
    engine._weight_epoch = weight_epoch
    wrapper.get_embedding_tokens_per_media_item.return_value = reported_counts or [
        [n] for n in counts
    ]
    compact, expanded, mask = [], [], []
    next_text_id, next_embedding = 1, 0
    for kind, n in layout:
        if kind == "text":
            for _ in range(n):
                compact.append(next_text_id)
                expanded.append(next_text_id)
                mask.append(None)
                next_text_id += 1
        else:
            compact.append(99)
            expanded.extend([-1] * n)
            mask.extend(range(next_embedding, next_embedding + n))
            next_embedding += n
    wrapper.expand_image_tokens.return_value = ([expanded], [mask])
    return _call_build_vlm_request(
        engine,
        torch.tensor(compact, dtype=torch.int64),
        media_tokens_preexpanded=False,
        media_hash_keychain=None if media_keys is None else tuple(media_keys),
        imgs_sizes=torch.tensor(imgs_sizes or [[2, 2]] * len(counts)),
        precomputed_block_hashes=precomputed_block_hashes,
    )


def test_changing_media_keeps_leading_text_blocks_and_changes_later_blocks():
    # 12 text tokens fill blocks 0-2; the 6 media tokens start block 3.
    layout = [("text", 12), ("media", 6), ("text", 6)]
    image_a = _build_positional_salt_request(layout, ("img-a",))
    image_b = _build_positional_salt_request(layout, ("img-b",))
    image_a_again = _build_positional_salt_request(layout, ("img-a",))

    hashes_a, hashes_b = image_a.precomputed_block_hashes, image_b.precomputed_block_hashes
    assert image_a.block_hash_salt == {12: _salted_media_hash("img-a")}
    assert len(hashes_a) == len(hashes_b) == 6
    # The text-only blocks still hit, and match a text-only request's blocks.
    text_only = compute_block_hashes_batched(image_a.prompt_tokens, _POSITIONAL_SALT_BLOCK_SIZE)
    assert hashes_a[:3] == hashes_b[:3] == text_only[:3]
    # The media block and every block after it (the chain) miss.
    assert all(a != b for a, b in zip(hashes_a[3:], hashes_b[3:]))
    # Sanity: an identical request reproduces every hash.
    assert image_a_again.precomputed_block_hashes == hashes_a


def test_changing_second_media_item_keeps_blocks_through_the_first_media():
    # Image A starts block 1, image B starts block 4.
    layout = [("text", 4), ("media", 4), ("text", 8), ("media", 4), ("text", 4)]
    base = _build_positional_salt_request(layout, ("img-a", "img-b")).precomputed_block_hashes
    request = _build_positional_salt_request(layout, ("img-a", "img-b2"))
    new_second = request.precomputed_block_hashes
    new_first = _build_positional_salt_request(layout, ("img-a2", "img-b")).precomputed_block_hashes

    assert request.block_hash_salt == {
        4: _salted_media_hash("img-a"),
        16: _salted_media_hash("img-b2"),
    }
    assert len(base) == len(new_second) == len(new_first) == 6
    # Changing B leaves blocks 0-3 (text, A, text) alone and changes blocks 4-5.
    assert new_second[:4] == base[:4]
    assert all(a != b for a, b in zip(new_second[4:], base[4:]))
    # Changing A leaves only the leading text block alone, even though B is unchanged.
    assert new_first[:1] == base[:1]
    assert all(a != b for a, b in zip(new_first[1:], base[1:]))


def test_media_hash_is_salted_with_the_size_its_item_was_preprocessed_to():
    layout = [("text", 4), ("media", 2), ("text", 2), ("media", 2), ("text", 4)]

    def build(first_size, second_size):
        return _build_positional_salt_request(
            layout, ("img-a", "img-b"), imgs_sizes=[first_size, second_size]
        )

    base = build((2, 2), (2, 2))
    resized_second = build((2, 2), (1, 4))

    assert base.media_hash_keychain == ("img-a", "img-b")
    assert resized_second.media_hash_keychain == ("img-a", "img-b")
    assert base.block_hash_salt == {4: _salted_media_hash("img-a"), 8: _salted_media_hash("img-b")}
    assert resized_second.block_hash_salt[4] == base.block_hash_salt[4]
    assert resized_second.block_hash_salt[8] == _salted_media_hash("img-b", ((1, 4),))
    assert resized_second.block_hash_salt[8] != base.block_hash_salt[8]


def test_media_items_sharing_a_block_all_contribute_to_that_block():
    # Blocks: [t t t t] [A t B t]. Both items start in block 1.
    layout = [("text", 4), ("media", 1), ("text", 1), ("media", 1), ("text", 1)]
    base = _build_positional_salt_request(layout, ("img-a", "img-b"))
    changed_a = _build_positional_salt_request(layout, ("img-a2", "img-b"))
    changed_b = _build_positional_salt_request(layout, ("img-a", "img-b2"))
    swapped = _build_positional_salt_request(layout, ("img-b", "img-a"))

    assert base.block_hash_salt == {4: _salted_media_hash("img-a"), 6: _salted_media_hash("img-b")}
    for other in (changed_a, changed_b, swapped):
        assert other.precomputed_block_hashes[0] == base.precomputed_block_hashes[0]
        assert other.precomputed_block_hashes[1] != base.precomputed_block_hashes[1]


def test_changing_text_after_a_block_crossing_image_drops_only_the_block_holding_its_tail():
    # Blocks: [t t A A] [A A t t]. Image A starts in block 0 and ends in block 1.
    layout = [("text", 2), ("media", 4), ("text", 2)]
    request = _build_positional_salt_request(layout, ("img-a",))
    edited_tokens = request.prompt_tokens.clone()
    edited_tokens[-1] += 1
    edited = compute_block_hashes_batched(
        edited_tokens, _POSITIONAL_SALT_BLOCK_SIZE, cache_salt=request.block_hash_salt
    )

    assert request.block_hash_salt == {2: _salted_media_hash("img-a")}
    assert len(request.precomputed_block_hashes) == len(edited) == 2
    # Block 0 still hits, with only the first part of the image cached.
    assert edited[0] == request.precomputed_block_hashes[0]
    # Block 1 misses, so the rest of the image is recomputed.
    assert edited[1] != request.precomputed_block_hashes[1]


@pytest.mark.parametrize(
    ("layout", "media_keys", "expected_salt"),
    [
        ([("media", 4), ("text", 4)], ("a",), {0: "a"}),
        ([("text", 6), ("media", 3), ("text", 3)], ("a",), {6: "a"}),
        (
            [("text", 2), ("media", 3), ("text", 1), ("media", 2), ("text", 2)],
            ("a", "b"),
            {2: "a", 6: "b"},
        ),
        ([("media", 2), ("media", 3), ("text", 3)], ("a", "b"), {0: "a", 2: "b"}),
    ],
    ids=["leading-media", "mid-block-start", "two-items-after-text", "adjacent-items"],
)
def test_salt_position_is_each_items_first_embedding_position(layout, media_keys, expected_salt):
    request = _build_positional_salt_request(layout, media_keys)

    expected_salt = {position: _salted_media_hash(key) for position, key in expected_salt.items()}
    assert request.block_hash_salt == expected_salt
    assert request.precomputed_block_hashes == compute_block_hashes_batched(
        request.prompt_tokens, _POSITIONAL_SALT_BLOCK_SIZE, cache_salt=expected_salt
    )


def test_packed_media_without_a_keychain_is_hashed_and_salted_per_item():
    layout = [("text", 4), ("media", 2), ("text", 2), ("media", 2), ("text", 4)]

    request = _build_positional_salt_request(layout, None)

    assert set(request.block_hash_salt) == {4, 8}


def test_zero_embedding_media_item_does_not_shift_later_salt_positions():
    layout = [("text", 4), ("media", 4), ("text", 4)]
    request = _build_positional_salt_request(layout, ("empty", "img"), reported_counts=[[0], [4]])

    assert request.block_hash_salt == {4: "img"}


@pytest.mark.parametrize(
    ("media_keys", "reported_counts", "message"),
    [
        (("a", "b", "c"), None, "Cannot align 3 media hashes with 2 media items"),
        (("packed",), None, "Cannot align 1 media hashes with 2 media items"),
        (("a", "b"), [[3], [2]], "do not match the expanded media positions"),
    ],
    ids=["too-many-keys", "single-key-for-two-items", "embedding-count-mismatch"],
)
def test_misaligned_media_keys_are_rejected(media_keys, reported_counts, message):
    layout = [("text", 4), ("media", 2), ("text", 2), ("media", 2), ("text", 2)]

    with pytest.raises(ValueError, match=message):
        _build_positional_salt_request(layout, media_keys, reported_counts=reported_counts)


def test_weight_epoch_invalidates_all_blocks_but_keeps_media_positions():
    layout = [("text", 12), ("media", 6), ("text", 6)]
    epoch0 = _build_positional_salt_request(layout, ("img-a",))
    epoch1 = _build_positional_salt_request(layout, ("img-a",), weight_epoch=1)

    assert epoch1.block_hash_salt == {0: "weight_epoch_1", 12: _salted_media_hash("img-a")}
    assert all(
        a != b for a, b in zip(epoch0.precomputed_block_hashes, epoch1.precomputed_block_hashes)
    )


def test_image_request_uses_externally_supplied_block_hashes():
    layout = [("text", 4), ("media", 4), ("text", 4)]
    request = _build_positional_salt_request(
        layout, ("img-a",), precomputed_block_hashes=[111, 222, 333]
    )

    assert request.precomputed_block_hashes == [111, 222, 333]


def test_prefix_caching_disabled_computes_no_block_hashes():
    layout = [("text", 4), ("media", 4), ("text", 4)]
    request = _build_positional_salt_request(layout, ("img-a",), enable_prefix_caching=False)

    assert not request.enable_prefix_caching
    assert request.precomputed_block_hashes == []


def test_stitched_second_turn_reuses_first_turn_blocks_up_to_its_new_media():
    # Turn 1: [t1-4] [A A t5-8..] -> blocks 0-1, image A in block 1.
    turn_one = _build_positional_salt_request([("text", 4), ("media", 2), ("text", 4)], ("img-a",))

    def build_turn_two(second_key):
        engine, wrapper = _build_mock_vlm_engine(torch.ones(4, 4))
        engine.context.enable_prefix_caching = True
        engine.context.block_size_tokens = _POSITIONAL_SALT_BLOCK_SIZE
        wrapper.get_embedding_tokens_per_media_item.return_value = [[2], [2]]
        # Exact expanded turn-1 prompt, then a compact suffix with a new image B.
        wrapper.build_preexpanded_media_token_mask.return_value = torch.tensor(
            [-1, -1, -1, -1, 0, 1, -1, -1, -1, -1], dtype=torch.int64
        )
        wrapper.expand_image_tokens.return_value = (
            [[9, 10, -1, -1, 11, 12, 13, 14]],
            [[None, None, 0, 1, None, None, None, None]],
        )
        compact = [1, 2, 3, 4, 99, 99, 5, 6, 7, 8, 9, 10, 99, 11, 12, 13, 14]
        return _call_build_vlm_request(
            engine,
            torch.tensor(compact, dtype=torch.int64),
            media_tokens_preexpanded=False,
            media_hash_keychain=("img-a", second_key),
            offload_params={PREFIX_MEDIA_COUNT_FIELD: 1, PREFIX_EXPANDED_TOKEN_COUNT_FIELD: 10},
            imgs_sizes=torch.tensor([[2, 2], [2, 2]]),
        )

    turn_two = build_turn_two("img-b")
    other_second_image = build_turn_two("img-c")

    # Image A sits at 4 and image B at 12 in the stitched sequence.
    assert turn_two.block_hash_salt == {
        4: _salted_media_hash("img-a"),
        12: _salted_media_hash("img-b"),
    }
    assert len(turn_two.precomputed_block_hashes) == 4
    # Every complete turn-1 block is reused, including the one holding image A.
    assert turn_two.precomputed_block_hashes[:2] == turn_one.precomputed_block_hashes
    # Changing only the new image leaves everything before its block untouched.
    assert other_second_image.precomputed_block_hashes[:3] == turn_two.precomputed_block_hashes[:3]
    assert other_second_image.precomputed_block_hashes[3] != turn_two.precomputed_block_hashes[3]


def test_build_vlm_request_reuses_cached_preprocessed_media_without_raw_input():
    engine, wrapper = _build_mock_vlm_engine(torch.ones(2, 4))
    cached_imgs = torch.ones(1, 2, 4)
    cached_sizes = torch.tensor([[2, 2]])
    cached_entry = dynamic_engine_multimodal._VisionCacheEntry(
        embedding=torch.ones(2, 4),
        modality="image",
        imgs=cached_imgs,
        num_tiles=None,
        num_img_embeddings_per_tile=0,
        imgs_sizes=cached_sizes,
        num_frames=None,
    )
    engine._get_cached_vision_entry = mock.Mock(return_value=cached_entry)
    engine._get_cached_vision_embedding.return_value = cached_entry.embedding
    wrapper.expand_image_tokens.return_value = ([[10, -1, -1, 20]], [[None, 0, 1, None]])

    with mock.patch.object(torch.cuda, "current_device", return_value=torch.device("cpu")):
        request = engine._build_vlm_request(
            request_id=1,
            prompt_str=None,
            tokens=torch.tensor([10, 42, 20], dtype=torch.int64),
            sampling_params=SamplingParams(num_tokens_to_generate=1, termination_id=0),
            imgs=None,
            num_tiles=None,
            num_img_embeddings_per_tile=0,
            imgs_sizes=None,
            media_hash_keychain=("client-media-key",),
        )

    wrapper._forward_vision_encoder.assert_not_called()
    assert request.imgs is cached_imgs
    assert request.imgs_sizes is cached_sizes
    assert request.image_embeddings is engine._get_cached_vision_embedding.return_value
    assert request.image_token_mask.tolist() == [-1, 0, 1, -1]


def test_vision_cache_lru_evicts_embedding_and_reusable_media_together():
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine.vision_embedding_cache_max_bytes = 64
    engine._vision_embedding_cache = OrderedDict()
    engine._vision_embedding_cache_bytes = 0
    engine._vision_cache_entry_nbytes = mock.Mock(return_value=32)

    def cache(key):
        engine._cache_vision_embedding(
            key,
            torch.ones(2),
            modality="image",
            imgs=torch.ones(2),
            imgs_sizes=torch.tensor([[1, 1]]),
        )

    cache("first")
    cache("second")
    assert engine._vision_embedding_cache_bytes == 64

    engine._get_cached_vision_embedding("first")
    cache("third")

    assert list(engine._vision_embedding_cache) == ["first", "third"]
    assert engine._get_cached_vision_entry("second", "image") is None
    assert engine._vision_embedding_cache_bytes == 64


def test_vision_cache_modality_mismatch_does_not_promote_entry():
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine.vision_embedding_cache_max_bytes = 64
    engine._vision_embedding_cache = OrderedDict(
        (
            ("image", _make_vision_cache_entry(torch.ones(1), modality="image")),
            ("video", _make_vision_cache_entry(torch.ones(1), modality="video")),
        )
    )

    assert engine._get_cached_vision_entry("image", "video") is None
    assert list(engine._vision_embedding_cache) == ["image", "video"]


def test_vision_cache_memory_accounting_ignores_cpu_tensors():
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    entry = _make_vision_cache_entry(
        torch.ones(2), imgs=torch.ones(2), imgs_sizes=torch.tensor([[1, 1]])
    )

    assert engine._vision_cache_entry_nbytes(entry) == 0


def test_vision_cache_retains_cpu_tensors_without_consuming_gpu_capacity():
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine.vision_embedding_cache_max_bytes = 1
    engine._vision_embedding_cache = OrderedDict()
    engine._vision_embedding_cache_bytes = 0
    embedding = torch.ones(2)
    imgs = torch.ones(3)
    imgs_sizes = torch.tensor([[1, 1]])

    engine._cache_vision_embedding(
        "cpu-entry", embedding, modality="image", imgs=imgs, imgs_sizes=imgs_sizes
    )

    entry = engine._get_cached_vision_entry("cpu-entry", "image")
    assert entry is not None
    assert entry.embedding is embedding
    assert entry.imgs is imgs
    assert entry.imgs_sizes is imgs_sizes
    assert engine._vision_embedding_cache_bytes == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_vision_cache_mixed_device_accounting_and_real_capacity_eviction():
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    gpu_embedding = torch.ones(2, device="cuda", dtype=torch.float32)
    gpu_num_tiles = torch.ones(1, device="cuda", dtype=torch.int64)
    mixed_entry = _make_vision_cache_entry(
        gpu_embedding,
        imgs=torch.ones(3),
        imgs_sizes=torch.tensor([[1, 1]]),
        num_tiles=gpu_num_tiles,
    )
    expected_bytes = (
        gpu_embedding.numel() * gpu_embedding.element_size()
        + gpu_num_tiles.numel() * gpu_num_tiles.element_size()
    )
    assert engine._vision_cache_entry_nbytes(mixed_entry) == expected_bytes

    engine.vision_embedding_cache_max_bytes = expected_bytes
    engine._vision_embedding_cache = OrderedDict()
    engine._vision_embedding_cache_bytes = 0
    engine._cache_vision_embedding(
        "first",
        gpu_embedding,
        modality="image",
        imgs=mixed_entry.imgs,
        num_tiles=gpu_num_tiles,
        imgs_sizes=mixed_entry.imgs_sizes,
    )
    assert engine._vision_embedding_cache_bytes == expected_bytes

    replacement_imgs = torch.ones(expected_bytes // 4, device="cuda", dtype=torch.float32)
    engine._cache_vision_embedding("second", torch.ones(1), modality="image", imgs=replacement_imgs)

    assert list(engine._vision_embedding_cache) == ["second"]
    assert engine._vision_embedding_cache["second"].embedding.device.type == "cpu"
    assert engine._vision_embedding_cache["second"].imgs.device.type == "cuda"
    assert engine._vision_embedding_cache_bytes == expected_bytes


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_vision_cache_rejects_entry_over_gpu_capacity():
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine.vision_embedding_cache_max_bytes = 4
    engine._vision_embedding_cache = OrderedDict()
    engine._vision_embedding_cache_bytes = 0

    engine._cache_vision_embedding(
        "oversized",
        torch.ones(2, device="cuda", dtype=torch.float32),
        modality="image",
        imgs=torch.ones(1),
    )

    assert "oversized" not in engine._vision_embedding_cache
    assert engine._vision_embedding_cache_bytes == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_vision_cache_accounts_for_retained_cuda_storage_once():
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    backing = torch.ones(1024, device="cuda", dtype=torch.float32)
    entry = _make_vision_cache_entry(
        backing[:1], imgs=backing[1:2], imgs_sizes=torch.tensor([[1, 1]])
    )

    assert engine._vision_cache_entry_nbytes(entry) == backing.untyped_storage().nbytes()


def test_schedule_requests_skips_cached_media_payload_and_preprocessing():
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine.is_mp_coordinator = True
    engine._drain_handoff_completion_notifications = mock.Mock(return_value=[])
    engine.model_parallel_publisher_socket = mock.Mock()
    engine._pending_signals = deque()
    engine._poll_pending_kv_imports = mock.Mock(return_value=0)
    engine._poll_pending_kv_pushes = mock.Mock(return_value=0)
    engine._generation_epoch = None
    engine.requests = {}
    engine.failed_request_ids = []
    engine.add_request = mock.Mock()
    cached_entry = dynamic_engine_multimodal._VisionCacheEntry(
        embedding=torch.ones(1),
        modality="image",
        imgs=torch.ones(1),
        num_tiles=torch.tensor([1]),
        num_img_embeddings_per_tile=1,
        imgs_sizes=None,
        num_frames=None,
    )
    engine._get_cached_vision_entry = mock.Mock(return_value=cached_entry)

    params = SamplingParams(num_tokens_to_generate=1, termination_id=-1)
    submit = Headers.SUBMIT_REQUEST.value
    media_meta = {
        "media_hash_keychain": ["shared-image"],
        "modality": "image",
        "media_tokens_preexpanded": True,
    }
    message = [
        msgpack.packb([submit, 17, params.serialize(), media_meta], use_bin_type=True),
        msgpack.packb([10, 99], use_bin_type=True),
        b"not-a-msgpack-payload",
        msgpack.packb(None, use_bin_type=True),
    ]
    engine.socket_for_receiving_requests = mock.Mock()
    engine.socket_for_receiving_requests.recv_multipart.side_effect = [
        message,
        dynamic_engine_coordinator.zmq.Again,
    ]

    with mock.patch.object(
        dynamic_engine_coordinator, "resolve_multimodal_data_for_engine"
    ) as resolve_multimodal_data:
        assert engine.schedule_requests() == 1

    resolve_multimodal_data.assert_not_called()
    engine.add_request.assert_called_once()
    args, kwargs = engine.add_request.call_args
    assert args[:2] == (17, [10, 99])
    assert kwargs == {
        "offload_params": None,
        "media_hash_keychain": ("shared-image",),
        "media_tokens_preexpanded": True,
    }


def _patch_count(imgs_sizes):
    """Embeddings per image for the mock encoder below: a 2x2-pixel patch grid, no merging."""
    return [(h // 2) * (w // 2) for h, w in imgs_sizes.tolist()]


def _arange_encoder(imgs, num_image_tiles=None, imgs_sizes=None):
    total = sum(_patch_count(imgs_sizes))
    return torch.arange(total, dtype=torch.float32).view(total, 1, 1)


def _waiting_image_request(request_id, imgs_sizes, *, media_hash_keychain=None):
    sizes = torch.tensor(imgs_sizes)
    count = sum(_patch_count(sizes))
    request = mock.Mock(spec=DynamicVLMInferenceRequest)
    request.request_id = request_id
    request.image_embeddings = None
    request.imgs = torch.full((1, count, 3), float(request_id))
    request.imgs_sizes = sizes
    request.image_token_mask = torch.tensor([-1] + list(range(count)) + [-1])
    request.deferred_image_embedding_count = count
    request.media_block_hash_index = (
        dict(enumerate(media_hash_keychain)) if media_hash_keychain else None
    )
    request.media_hash_keychain = tuple(media_hash_keychain) if media_hash_keychain else None
    request.num_img_embeddings_per_tile = 0
    request.video_frame_indices = None
    request.video_fps = None
    return request


def _build_waiting_engine(requests, *, max_tokens=4096):
    """An engine whose waiting queue holds ``requests`` and whose wrapper encodes arange()."""
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    wrapper = mock.Mock()
    wrapper._forward_vision_encoder.side_effect = _arange_encoder
    engine.controller = mock.Mock(inference_wrapped_model=wrapper)
    engine.context = mock.Mock(max_tokens=max_tokens)
    by_id = {request.request_id: request for request in requests}
    engine.get_request = lambda request_id: by_id[request_id]
    engine.waiting_request_ids = deque(by_id)
    engine._has_deferred_image_encodes = True
    engine.vision_embedding_cache_max_bytes = 0
    engine._get_cached_vision_embedding = mock.Mock(return_value=None)
    engine._cache_vision_embedding = mock.Mock()
    engine._handle_failed_request = mock.Mock()
    return engine, wrapper


def _encode_waiting(engine):
    with mock.patch.object(torch.cuda, "current_device", return_value=torch.device("cpu")):
        engine._encode_waiting_images()


def test_build_vlm_request_defers_encode_with_the_expected_embedding_count():
    engine, wrapper = _build_mock_vlm_engine(torch.ones(2, 4))
    wrapper.expand_image_tokens.return_value = ([[10, -1, -1, 20]], [[None, 0, 1, None]])

    request = _call_build_vlm_request(
        engine, torch.tensor([10, 42, 20], dtype=torch.int64), media_tokens_preexpanded=False
    )

    wrapper._forward_vision_encoder.assert_not_called()
    engine._cache_vision_embedding.assert_not_called()
    assert request.image_embeddings is None
    assert request.deferred_image_embedding_count == 2
    assert request.image_token_mask.tolist() == [-1, 0, 1, -1]
    assert torch.equal(request.imgs, torch.ones(1, 2, 4))
    assert engine._has_deferred_image_encodes is True
    _, kwargs = engine.context.add_vlm_request_data.call_args
    assert kwargs["image_embeddings"] is None


def test_encode_waiting_images_does_not_recache_a_cache_hit():
    hit = _waiting_image_request(1, [[4, 4]], media_hash_keychain=("hit",))
    fresh = _waiting_image_request(2, [[4, 4]])
    other = _waiting_image_request(3, [[2, 4]])
    engine, _ = _build_waiting_engine([hit, fresh, other])
    engine._get_cached_vision_embedding.side_effect = lambda key: (
        torch.full((4, 1, 1), 7.0) if key == ("hit",) else None
    )

    _encode_waiting(engine)

    cached_ids = [c.args[0] for c in engine.context.add_vlm_request_data.call_args_list]
    assert cached_ids == [1, 2, 3]
    assert engine._cache_vision_embedding.call_count == 2  # the two freshly encoded ones
    assert hit.image_embeddings.flatten().tolist() == [7.0] * 4
    assert hit.deferred_image_embedding_count is None


def test_encode_waiting_images_handles_out_of_memory_per_request():
    requests = [_waiting_image_request(1, [[4, 4]]), _waiting_image_request(2, [[4, 4]])]
    engine, wrapper = _build_waiting_engine(requests)
    wrapper._forward_vision_encoder.side_effect = torch.cuda.OutOfMemoryError("CUDA OOM")

    _encode_waiting(engine)  # must not raise: the engine loop stays up

    # One shared attempt, then one per-request attempt each; both requests fail on their own.
    assert wrapper._forward_vision_encoder.call_count == 3
    assert sorted(c.args[0] for c in engine._handle_failed_request.call_args_list) == [1, 2]
    assert list(engine.waiting_request_ids) == []
    assert engine._has_deferred_image_encodes is False


def test_encode_waiting_images_keeps_the_flag_when_a_pass_is_interrupted():
    requests = [_waiting_image_request(1, [[4, 4]]), _waiting_image_request(2, [[4, 4]])]
    engine, wrapper = _build_waiting_engine(requests)
    engine._get_cached_vision_embedding.side_effect = RuntimeError("cache lookup broke")

    with pytest.raises(RuntimeError):
        _encode_waiting(engine)

    wrapper._forward_vision_encoder.assert_not_called()
    assert engine._has_deferred_image_encodes is True  # the next pass retries them


def test_encode_waiting_images_falls_back_per_request_after_a_count_mismatch(caplog):
    requests = [_waiting_image_request(1, [[4, 4]]), _waiting_image_request(2, [[2, 4]])]
    engine, wrapper = _build_waiting_engine(requests)
    wrapper._forward_vision_encoder.side_effect = (
        lambda imgs, num_image_tiles=None, imgs_sizes=None: (
            torch.zeros(1, 1, 1)
            if len(imgs_sizes) > 1
            else _arange_encoder(imgs, imgs_sizes=imgs_sizes)
        )
    )

    with caplog.at_level(logging.WARNING, logger=dynamic_engine_multimodal.logger.name):
        _encode_waiting(engine)

    assert "shared vision encoding of 2 requests failed" in caplog.text
    assert all(request.image_embeddings is not None for request in requests)
    engine._handle_failed_request.assert_not_called()
    # Only this group fell back: later image requests are still deferred and batched.
    assert engine._can_defer_image_encode(
        imgs=torch.ones(1, 4, 3), num_tiles=None, imgs_sizes=torch.tensor([[4, 4]]), num_frames=None
    )


def test_refresh_leaves_a_waiting_deferred_request_to_the_shared_encode():
    request = _waiting_image_request(7, [[4, 4]])
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine.waiting_request_ids = deque([7])
    engine._has_deferred_image_encodes = False
    wrapper = mock.Mock()
    engine.controller = mock.Mock(inference_wrapped_model=wrapper)

    engine._refresh_vlm_request_data(request)

    wrapper._forward_vision_encoder.assert_not_called()
    assert request.image_embeddings is None
    assert engine._has_deferred_image_encodes is True


def test_build_vlm_request_encodes_at_admission_for_non_concatenable_layout():
    engine, wrapper = _build_mock_vlm_engine(torch.ones(2, 4))
    wrapper.expand_image_tokens.return_value = ([[10, -1, -1, 20]], [[None, 0, 1, None]])
    params = SamplingParams(num_tokens_to_generate=1, termination_id=0)

    with mock.patch.object(torch.cuda, "current_device", return_value=torch.device("cpu")):
        request = engine._build_vlm_request(
            request_id=1,
            prompt_str=None,
            tokens=torch.tensor([10, 42, 20], dtype=torch.int64),
            sampling_params=params,
            imgs=torch.ones(2, 3, 4, 4),  # [N, C, H, W]: not a patch layout the engine can concat
            num_tiles=None,
            num_img_embeddings_per_tile=0,
            imgs_sizes=torch.tensor([[2, 2]]),
            media_tokens_preexpanded=False,
        )

    wrapper._forward_vision_encoder.assert_called_once()
    assert request.deferred_image_embedding_count is None


def test_schedule_waiting_requests_encodes_deferred_images_first():
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    order = []
    engine._encode_waiting_images = mock.Mock(side_effect=lambda: order.append("encode"))
    engine.schedule_non_chunked_prefill = mock.Mock(side_effect=lambda: order.append("prefill"))
    engine.enable_chunked_prefill = False
    engine.waiting_request_ids = deque()
    engine._generation_epoch = None

    engine.schedule_waiting_requests()

    assert order == ["encode", "prefill"]


def test_encode_waiting_images_shares_one_encoder_call():
    text_request = mock.Mock(spec=DynamicInferenceRequest)
    text_request.request_id = 2
    requests = [
        _waiting_image_request(1, [[4, 4]]),  # 4 embeddings
        text_request,
        _waiting_image_request(3, [[2, 4], [4, 4]]),  # 2 + 4 embeddings
    ]
    engine, wrapper = _build_waiting_engine(requests)

    _encode_waiting(engine)

    wrapper._forward_vision_encoder.assert_called_once()
    encoder_args, encoder_kwargs = wrapper._forward_vision_encoder.call_args
    assert encoder_args[0].shape == (1, 10, 3)
    assert encoder_args[0][0, :4, 0].tolist() == [1.0] * 4
    assert encoder_args[0][0, 4:, 0].tolist() == [3.0] * 6
    assert encoder_kwargs["imgs_sizes"].tolist() == [[4, 4], [2, 4], [4, 4]]
    assert requests[0].image_embeddings.flatten().tolist() == [0.0, 1.0, 2.0, 3.0]
    assert requests[2].image_embeddings.flatten().tolist() == [4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
    assert [c.args[0] for c in engine.context.add_vlm_request_data.call_args_list] == [1, 3]
    assert engine._cache_vision_embedding.call_count == 2
    assert list(engine.waiting_request_ids) == [1, 2, 3]
    engine._handle_failed_request.assert_not_called()


def test_encode_waiting_images_copies_shared_slices_that_go_into_the_cache():
    keyed_request = _waiting_image_request(1, [[4, 4]], media_hash_keychain=("a",))
    unkeyed_request = _waiting_image_request(2, [[4, 4]])
    engine, wrapper = _build_waiting_engine([keyed_request, unkeyed_request])
    engine.vision_embedding_cache_max_bytes = 1 << 20

    _encode_waiting(engine)

    wrapper._forward_vision_encoder.assert_called_once()
    # The cache sizes an entry by its storage, so a cached slice must own its memory.
    (cached,) = [c.args[1] for c in engine._cache_vision_embedding.call_args_list if c.args[0]]
    assert cached.untyped_storage().nbytes() == cached.numel() * cached.element_size()
    assert keyed_request.image_embeddings is cached
    shared = unkeyed_request.image_embeddings
    assert shared.untyped_storage().nbytes() > shared.numel() * shared.element_size()
    assert keyed_request.image_embeddings.flatten().tolist() == [0.0, 1.0, 2.0, 3.0]
    assert unkeyed_request.image_embeddings.flatten().tolist() == [4.0, 5.0, 6.0, 7.0]


def test_encode_waiting_images_skips_requests_already_encoded_or_cached():
    encoded_request = _waiting_image_request(1, [[4, 4]])
    encoded_request.image_embeddings = torch.zeros(4, 1, 1)
    cached_request = _waiting_image_request(2, [[4, 4]], media_hash_keychain=("hit",))
    fresh_request = _waiting_image_request(3, [[4, 4]])
    engine, wrapper = _build_waiting_engine([encoded_request, cached_request, fresh_request])
    engine._get_cached_vision_embedding.side_effect = lambda key: (
        torch.full((4, 1, 1), 7.0) if key == ("hit",) else None
    )

    _encode_waiting(engine)

    # Only the fresh request needs the encoder, and alone it takes the per-request path.
    wrapper._forward_vision_encoder.assert_called_once()
    assert wrapper._forward_vision_encoder.call_args.kwargs["imgs_sizes"].tolist() == [[4, 4]]
    assert cached_request.image_embeddings.flatten().tolist() == [7.0] * 4
    assert fresh_request.image_embeddings.flatten().tolist() == [0.0, 1.0, 2.0, 3.0]
    assert encoded_request.image_embeddings.flatten().tolist() == [0.0] * 4


def test_encode_waiting_images_encodes_shared_media_key_once():
    requests = [
        _waiting_image_request(1, [[4, 4]], media_hash_keychain=("same",)),
        _waiting_image_request(2, [[4, 4]], media_hash_keychain=("same",)),
        _waiting_image_request(3, [[2, 4]], media_hash_keychain=("other",)),
    ]
    engine, wrapper = _build_waiting_engine(requests)

    _encode_waiting(engine)

    wrapper._forward_vision_encoder.assert_called_once()
    assert wrapper._forward_vision_encoder.call_args.kwargs["imgs_sizes"].tolist() == [
        [4, 4],
        [2, 4],
    ]
    assert requests[0].image_embeddings.flatten().tolist() == [0.0, 1.0, 2.0, 3.0]
    assert torch.equal(requests[1].image_embeddings, requests[0].image_embeddings)
    assert requests[2].image_embeddings.flatten().tolist() == [4.0, 5.0]


def test_encode_waiting_images_caps_each_shared_call_at_max_tokens():
    requests = [_waiting_image_request(i, [[4, 4]]) for i in (1, 2, 3)]  # 4 embeddings each
    engine, wrapper = _build_waiting_engine(requests, max_tokens=8)

    _encode_waiting(engine)

    # 4 + 4 fits the budget; the third request is alone and takes the per-request path.
    sizes = [
        c.kwargs["imgs_sizes"].tolist() for c in wrapper._forward_vision_encoder.call_args_list
    ]
    assert sizes == [[[4, 4], [4, 4]], [[4, 4]]]
    for request in requests:
        assert request.image_embeddings.flatten().tolist() == [0.0, 1.0, 2.0, 3.0] or (
            request.image_embeddings.flatten().tolist() == [4.0, 5.0, 6.0, 7.0]
        )
    assert all(request.image_embeddings is not None for request in requests)


def test_encode_waiting_images_falls_back_per_request_when_shared_call_fails(caplog):
    requests = [_waiting_image_request(1, [[4, 4]]), _waiting_image_request(2, [[4, 4]])]
    engine, wrapper = _build_waiting_engine(requests)

    def _encode(imgs, num_image_tiles=None, imgs_sizes=None):
        if len(imgs_sizes) > 1:
            raise RuntimeError("encoder exploded")
        return _arange_encoder(imgs, imgs_sizes=imgs_sizes)

    wrapper._forward_vision_encoder.side_effect = _encode

    with caplog.at_level(logging.WARNING, logger=dynamic_engine_multimodal.logger.name):
        _encode_waiting(engine)

    assert "shared vision encoding of 2 requests failed" in caplog.text
    assert wrapper._forward_vision_encoder.call_count == 3
    for request in requests:
        assert request.image_embeddings.flatten().tolist() == [0.0, 1.0, 2.0, 3.0]
    engine._handle_failed_request.assert_not_called()


def test_encode_waiting_images_fails_only_the_request_whose_encode_is_wrong():
    bad_request = _waiting_image_request(1, [[4, 4]])
    good_request = _waiting_image_request(2, [[2, 4]])
    engine, wrapper = _build_waiting_engine([bad_request, good_request])

    def _encode(imgs, num_image_tiles=None, imgs_sizes=None):
        total = sum(_patch_count(imgs_sizes))
        if total == 6:  # the shared call: wrong total forces the per-request fallback
            return torch.zeros(5, 1, 1)
        if total == 4:  # bad_request alone: still one embedding short
            return torch.zeros(3, 1, 1)
        return _arange_encoder(imgs, imgs_sizes=imgs_sizes)

    wrapper._forward_vision_encoder.side_effect = _encode

    _encode_waiting(engine)

    engine._handle_failed_request.assert_called_once_with(
        1, stage="encode its images before prefill"
    )
    bad_request.add_event_error_nontransient.assert_called_once()
    assert list(engine.waiting_request_ids) == [2]
    assert bad_request.image_embeddings is None
    assert good_request.image_embeddings.flatten().tolist() == [0.0, 1.0]
    assert [c.args[0] for c in engine.context.add_vlm_request_data.call_args_list] == [2]


def test_encode_waiting_images_returns_at_once_without_deferred_admissions():
    engine, wrapper = _build_waiting_engine([_waiting_image_request(1, [[4, 4]])])
    engine._has_deferred_image_encodes = False
    engine.get_request = mock.Mock(side_effect=AssertionError("queue must not be scanned"))

    _encode_waiting(engine)

    wrapper._forward_vision_encoder.assert_not_called()


def test_encode_waiting_images_clears_the_flag_once_the_queue_is_encoded():
    request = _waiting_image_request(1, [[4, 4]])
    engine, _ = _build_waiting_engine([request, _waiting_image_request(2, [[4, 4]])])

    _encode_waiting(engine)

    assert engine._has_deferred_image_encodes is False
    assert request.deferred_image_embedding_count is None


def test_encode_waiting_images_concatenates_two_dimensional_patch_tensors():
    requests = [_waiting_image_request(1, [[4, 4]]), _waiting_image_request(2, [[2, 4]])]
    for request in requests:
        request.imgs = request.imgs[0]  # [P, F]
    engine, wrapper = _build_waiting_engine(requests)

    _encode_waiting(engine)

    wrapper._forward_vision_encoder.assert_called_once()
    assert wrapper._forward_vision_encoder.call_args.args[0].shape == (6, 3)
    assert requests[0].image_embeddings.flatten().tolist() == [0.0, 1.0, 2.0, 3.0]
    assert requests[1].image_embeddings.flatten().tolist() == [4.0, 5.0]


def test_encode_waiting_images_falls_back_per_request_on_mixed_layouts(caplog):
    requests = [_waiting_image_request(1, [[4, 4]]), _waiting_image_request(2, [[2, 4]])]
    requests[1].imgs = requests[1].imgs[0]  # one [P, F] among [1, P, F]
    engine, wrapper = _build_waiting_engine(requests)

    with caplog.at_level(logging.WARNING, logger=dynamic_engine_multimodal.logger.name):
        _encode_waiting(engine)

    assert "cannot concatenate image tensors" in caplog.text
    assert wrapper._forward_vision_encoder.call_count == 2
    assert all(request.image_embeddings is not None for request in requests)


def test_encode_waiting_images_fails_duplicates_of_a_failed_primary():
    primary = _waiting_image_request(1, [[4, 4]], media_hash_keychain=("same",))
    duplicate = _waiting_image_request(2, [[4, 4]], media_hash_keychain=("same",))
    engine, wrapper = _build_waiting_engine([primary, duplicate])
    wrapper._forward_vision_encoder.side_effect = RuntimeError("encoder exploded")

    _encode_waiting(engine)

    assert sorted(c.args[0] for c in engine._handle_failed_request.call_args_list) == [1, 2]
    assert list(engine.waiting_request_ids) == []
    engine._cache_vision_embedding.assert_not_called()


def test_encode_waiting_images_duplicates_share_the_primary_without_recaching():
    primary = _waiting_image_request(1, [[4, 4]], media_hash_keychain=("same",))
    duplicate = _waiting_image_request(2, [[4, 4]], media_hash_keychain=("same",))
    engine, _ = _build_waiting_engine([primary, duplicate])

    _encode_waiting(engine)

    assert engine._cache_vision_embedding.call_count == 1
    assert torch.equal(duplicate.image_embeddings, primary.image_embeddings)
    assert [c.args[0] for c in engine.context.add_vlm_request_data.call_args_list] == [1, 2]


def test_encode_waiting_images_fails_only_the_member_whose_count_disagrees():
    short_request = _waiting_image_request(1, [[4, 4]])
    short_request.deferred_image_embedding_count = 3  # admission count disagrees with its mask
    other_request = _waiting_image_request(2, [[2, 4]])
    engine, wrapper = _build_waiting_engine([short_request, other_request])

    _encode_waiting(engine)

    # The shared call returns 4 + 2 = 6 rows against the 3 + 2 = 5 the counts expect, so the
    # group is encoded per request: the first request's 4 rows disagree with its count of 3 and
    # only it fails.
    engine._handle_failed_request.assert_called_once_with(
        1, stage="encode its images before prefill"
    )
    assert list(engine.waiting_request_ids) == [2]
    assert other_request.image_embeddings is not None


def teardown_module(module):
    # inference_optimized MoE parametrizations use the default 'vllm' grouped-GEMM
    # backend, which allocates class-level persistent intermediate buffers at
    # context init. Release them so no GPU memory or state leaks across modules.
    VllmFusedMoeBuffers._delete_buffers()


def skip_if_mamba_sequence_packing_not_available(model_provider: str, ssm_mixer: str = "mamba"):
    if model_provider != "hybrid":
        return
    if ssm_mixer == "gdn":
        # GDN packing rides on FLA, which every GDN test already gates on
        # separately via HAVE_FLA.
        return
    skip_if_sequence_packing_not_available(ssm_mixer)


def set_rounder(value):
    """Utility function to set the DynamicInferenceContext rounder."""
    DynamicInferenceContext.ROUNDER = value  # For backwards compatibility
    DynamicInferenceContext.TOKEN_ROUNDER = value
    DynamicInferenceContext.REQUEST_ROUNDER = value


def reset_rounder():
    """Restore the production rounders; set_rounder(64) would leave REQUEST_ROUNDER at 64."""
    DynamicInferenceContext.ROUNDER = TOKEN_ROUNDER
    DynamicInferenceContext.TOKEN_ROUNDER = TOKEN_ROUNDER
    DynamicInferenceContext.REQUEST_ROUNDER = 4  # the default in dynamic_context.py


def mock_forward(input_ids, position_ids, attention_mask, *args, **kwargs):
    """Mock forward function to avoid numerics issues with random inputs."""
    return torch.randn(
        input_ids.size(0),
        input_ids.size(1),
        kwargs["vocab_size"],
        device=input_ids.device,
        dtype=torch.bfloat16,
    )


class _StreamingTransportTokenizer:
    """Pickle-safe tokenizer for the real coordinator transport test."""

    vocab_size = 100
    bos = None

    def tokenize(self, prompt):
        return prompt if isinstance(prompt, list) else [ord(char) % 99 for char in prompt]

    def detokenize(self, tokens, **_kwargs):
        return "".join(f"<{token}>" for token in tokens)


@dataclass
class DynamicEngineTestConfig:
    """Test configuration args."""

    random_seed = 123
    vocab_size = 100

    num_requests: int = 8
    min_prompt_length: int = 4
    max_prompt_length: int = 16
    num_tokens_to_generate: Optional[int] = 4
    num_tokens_total: Optional[int] = None
    max_sequence_length: Optional[int] = None

    num_gap_steps: int = 2

    context_buffer_size_gb: float = 0.1  # enough room for all tokens.
    context_paused_buffer_size_gb: float | None = None
    context_block_size_tokens: int = 256
    context_max_requests: Optional[int] = None
    context_max_tokens: Optional[int] = None
    tensor_model_parallel_size: int = 1
    pipeline_model_parallel_size: int = 1
    expert_model_parallel_size: int = 1
    expert_tensor_parallel_size: Optional[int] = None
    # EP process groups can also exercise dense models; build MoE layers only
    # when a test explicitly owns that model behavior.
    use_moe_layer_spec: bool = False
    num_moe_experts: Optional[int] = None
    moe_grouped_gemm: Optional[bool] = None
    moe_token_dispatcher_type: str = "alltoall"
    sequence_parallel: bool = False

    use_fixed_output_lengths: bool = False
    num_cuda_graphs: int = None
    use_cuda_graphs_for_non_decode_steps: bool = True
    cuda_graph_all_prefills: bool = False
    # Defaults to the production default (HYBRID: exponential prefill/mixed graphs,
    # linear decode-only graphs). Tests that assert on exact token counts can pin a
    # single distribution here.
    cuda_graph_sizing_distribution: CudaGraphSizingDistribution = CudaGraphSizingDistribution.HYBRID
    cuda_graph_mixed_prefill_count: Optional[int] = 16
    cuda_graph_max_tokens: int = 512
    cuda_graph_warmup_steps: int = 3
    fp8: bool = False
    fp8_recipe: str = "tensorwise"
    zero_model_parameters: bool = False
    batch_invariant_mode: bool = False
    batch_invariant_backend: str = "te_native"
    hidden_size: Optional[int] = None
    model_provider: str = "gpt"
    flash_attention_version: Optional[int] = 2
    # Which linear-attention mixer a hybrid stack uses ("mamba", "gdp", or
    # "gdn"). Ignored unless model_provider == "hybrid": all three build a
    # HybridModel, and only the layer pattern and stack spec (and so the
    # mixer) differ.
    ssm_mixer: str = "mamba"
    return_log_probs: bool = False
    top_n_logprobs: int = 0
    logprobs_mode: str = "raw_logprobs"
    request_metadata_types: Optional[List[Tuple[str, torch.dtype]]] = None
    materialize_only_last_token_logits: bool = True
    skip_prompt_log_probs: bool = False
    enable_chunked_prefill: bool = False
    enable_prefix_caching: bool = False
    # Hybrid (Mamba) models need a Mamba-state cache budget for prefix caching to skip any
    # prefill. Left None, `DynamicInferenceContext` logs a warning and runs in memory-only
    # mode: prefixes are deduplicated but `prefix_skip_tokens` is forced to 0, so every token
    # is recomputed and `engine._prefill_tokens_skipped` stays 0.
    prefix_caching_mamba_gb: Optional[float] = None
    prefix_caching_eviction_policy: PrefixCachingEvictionPolicy = (
        PrefixCachingEvictionPolicy.REF_ZERO
    )
    cuda_graph_modules: List[CudaGraphModule] = field(default_factory=list)
    inference_cuda_graph_scope: InferenceCudaGraphScope = InferenceCudaGraphScope.block
    cuda_graph_impl: Optional[str] = None
    force_build_cuda_graphs: bool = False
    defer_cuda_graph_creation: bool = False
    transformer_impl: str = "local"
    inference_grouped_gemm_backend: str = "vllm"
    inference_moe_nvfp4_recipe: Optional[str] = None
    normalization: str = "LayerNorm"
    inference_moe_token_dispatcher_type: str = "nccl"
    moe_enable_routing_replay: bool = False
    moe_router_topk: int = 2
    moe_router_pre_softmax: bool = False
    moe_router_score_function: str = "softmax"
    moe_num_hash_layers: int = 0
    moe_apply_probs_on_input: bool = False
    moe_latent_size: Optional[int] = None
    moe_use_norm_before_up_proj: bool = False
    # If False, do not build cuda graphs in the tests, even if
    # num_cuda_graphs is set.
    # For tests concerning cuda-graph warmups, we set this to False
    # to avoid the overhead of building the graphs, which is not
    # relevant to the test. The tests only check if the required
    # context attributes are set correctly.
    suspend_resume_interval: Optional[int] = None
    # Build the engine SUSPENDED; _run_test resumes it before adding requests.
    start_suspended: bool = False
    kv_cache_management_mode: str = "persist"
    kv_transport_backend: str = "nixl"
    static_kv_memory_pointers: bool = True
    allow_stale_multimodal_embeddings: bool = False
    track_generated_token_events: bool = False
    track_paused_request_events: bool = False
    num_speculative_tokens: int = 0
    mtp_num_layers: Optional[int] = None
    mamba_replay_ssm: bool = False
    mamba_replay_buffer_len: int = 16
    # A repeated (rather than per-depth) MTP head is one of the gates on
    # DynamicInferenceContext.enable_mtp_kv_cache; set it to exercise the MTP draft KV cache.
    mtp_use_repeated_layer: bool = False
    # Required by TextGenerationController when cuda_graph_impl == "local" and EP > 1: the
    # graphs are captured with expert padding enabled, so the router must keep it on.
    moe_pad_experts_for_cuda_graph_inference: bool = False
    # Layer block for ONE MTP depth in the hybrid pattern ("<main>/<mtp>/<mtp>/..."); every
    # depth section must be identical. "M" (recurrent) is the historical default. A head that
    # is exactly one attention layer -- e.g. "*-" -- is what enables the MTP draft KV cache;
    # a recurrent head has no KV to append, so the gate stays off. See
    # DynamicInferenceContext.enable_mtp_kv_cache.
    mtp_layer_pattern: str = "M"
    # Required by transformer_config validation when transformer_impl == "inference_optimized"
    # and num_moe_experts is set: fp32 routing avoids dtype conversions during decode.
    moe_router_dtype: Optional[str] = None
    position_embedding_type: Optional[str] = None
    use_flashinfer_fused_rope: Optional[bool] = None
    sampling_backend: str = 'torch'
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 0.0
    offset_sampling_seed_by_dp_rank: bool = True
    async_sched_mode: AsyncScheduleMode = AsyncScheduleMode.ASYNC
    engine_cls: Optional[type] = None
    # Tests leave process-wide GC alone unless they exercise a gc mode.
    gc_mode: str = "default"
    # Sliding-window attention config. When `window_size` is None, SWA is
    # disabled and all layers do full causal attention. When set to a
    # `(left, right)` tuple, layers selected by `window_attn_skip_freq` use a
    # local window of `left` past tokens and `right` future tokens.
    window_size: Optional[Tuple[int, int]] = None
    window_attn_skip_freq: Optional[int] = None
    # Sink (off-by-one / learnable) softmax — exercises the post-hoc LSE
    # rescale path inside Attention.flash_decode_and_prefill. Default keeps
    # behavior unchanged for existing tests.
    softmax_type: str = "vanilla"

    def __post_init__(self):
        if self.position_embedding_type is None:
            self.position_embedding_type = (
                "none" if self.num_speculative_tokens else "learned_absolute"
            )

        # Preserve the historical test-harness behavior while allowing tests to
        # build dormant or repeated MTP layers independently of active speculation.
        if self.mtp_num_layers is None:
            self.mtp_num_layers = self.num_speculative_tokens

        # Compute max_sequence_length.
        if self.max_sequence_length is None:
            assert self.num_tokens_to_generate is None or self.num_tokens_total is None
            if self.num_tokens_to_generate is not None:
                self.max_sequence_length = (
                    self.max_prompt_length
                    + self.num_tokens_to_generate
                    + self.num_speculative_tokens
                )
            else:
                assert self.num_tokens_total is not None
                self.max_sequence_length = self.num_tokens_total + self.num_speculative_tokens

        # Default paused buffer size.
        if self.context_paused_buffer_size_gb is None:
            self.context_paused_buffer_size_gb = 0.2 * self.context_buffer_size_gb


def run_paused_behind_stalled_chunked_prefill(
    test_case, *, mock_forward: bool, **test_config_kwargs
) -> "DynamicEngineTestEnv":
    """Drive decode requests into a pause behind a chunked prefill that has taken the pool.

    Two decode requests hold one block each while a chunked prefill takes every other
    block between its chunks. When both decode requests cross into a second block on the
    same step, they pause with no free block left. Their blocks fit the paused retention
    budget, so nothing is evicted, and no request is active. The chunked prefill cannot take
    its next chunk without a free block, and a paused request cannot resume without one:
    every request waits on the others. The engine must evict a paused request in this state
    so the batch makes progress, and no step boundary may leave paused requests with nothing
    active. (An expert-parallel rank in that state runs its dummy forward with the paused
    requests resident, which fails on their rows or on a missing recurrent-state slot.)

    Args:
        test_case: The engine test class instance (provides `_build_test_env`).
        mock_forward (bool): Replace the model forward with fixed greedy logits.
        **test_config_kwargs: Extra `DynamicEngineTestConfig` fields.

    Returns:
        DynamicEngineTestEnv: The finished test environment.
    """
    block_size_tokens = 256
    pool_block_count = 8  # One is the dummy block, so seven are usable.
    paused_block_count = 2
    decode_prompt_length = 200  # One block; the second is needed after 56 decode steps.
    decode_tokens_to_generate = 64
    # The chunked prompt needs six blocks; with the decode requests holding two of the seven
    # usable blocks, it stalls after five.
    chunked_prompt_length = 6 * block_size_tokens
    chunked_tokens_to_generate = 4

    base_kwargs = dict(
        num_requests=1,
        max_sequence_length=chunked_prompt_length + chunked_tokens_to_generate,
        context_block_size_tokens=block_size_tokens,
        context_max_requests=4,
        context_max_tokens=128,
        enable_chunked_prefill=True,
    )
    base_kwargs.update(test_config_kwargs)
    probe_context = test_case._build_test_env(DynamicEngineTestConfig(**base_kwargs)).engine.context
    block_size_bytes = probe_context.block_size_bytes
    # Size the buffers in whole blocks (+ half a block against float rounding). A hybrid model
    # with max_requests set takes the recurrent state for max_requests out of both buffers in
    # proportion, so add that back in the same proportion.
    kv_bytes = (pool_block_count + 0.5) * block_size_bytes
    paused_kv_bytes = (paused_block_count + 0.5) * block_size_bytes
    if probe_context.is_hybrid_model:
        state_bytes_per_request = probe_context.num_mamba_layers * sum(
            math.prod(shape) * dtype.itemsize
            for shape, dtype in (
                (probe_context.mamba_conv_states_shape, probe_context.mamba_conv_states_dtype),
                (probe_context.mamba_ssm_states_shape, probe_context.mamba_ssm_states_dtype),
            )
        )
        state_bytes = base_kwargs["context_max_requests"] * state_bytes_per_request
        scale = 1 + state_bytes / (kv_bytes + paused_kv_bytes)
        kv_bytes, paused_kv_bytes = kv_bytes * scale, paused_kv_bytes * scale
    del probe_context

    test_config = DynamicEngineTestConfig(
        context_buffer_size_gb=kv_bytes / 1024**3,
        context_paused_buffer_size_gb=paused_kv_bytes / 1024**3,
        **base_kwargs,
    )
    env = test_case._build_test_env(test_config)
    engine = env.engine
    context = engine.context
    allocator = context.kv_block_allocator
    assert allocator.pool_size == pool_block_count
    assert allocator.paused_limit == paused_block_count

    vocab_size = test_config.vocab_size
    if mock_forward:

        def mock_greedy_forward(*args, **kwargs):
            tokens = kwargs.get("tokens", args[0] if args else kwargs.get("input_ids"))
            logits = torch.zeros(
                *tokens.shape, vocab_size, device=tokens.device, dtype=torch.bfloat16
            )
            logits[:, :, 1] = 100.0
            if test_config.materialize_only_last_token_logits:
                logits = context.last_token_logits(logits).unsqueeze(0)
            return logits

        engine.controller.inference_wrapped_model.model.forward = mock_greedy_forward

    # Same prompts on every rank, so expert-parallel peers take identical steps.
    generator = torch.Generator().manual_seed(1234)

    def make_request(request_id, prompt_length, num_tokens_to_generate):
        return DynamicInferenceRequest(
            request_id=request_id,
            prompt_tokens=torch.randint(
                2, vocab_size, (prompt_length,), dtype=torch.int64, generator=generator
            ).cuda(),
            sampling_params=SamplingParams(
                num_tokens_to_generate=num_tokens_to_generate, termination_id=-1
            ),
        )

    finished_requests = []

    def step():
        finished_requests.extend(engine.step_modern()["finished_requests"])
        # A paused request needs a free block to resume. With none active, nothing in the
        # batch will release one, so the step must not end in this state.
        active_request_count = context.total_request_count - context.paused_request_count
        assert active_request_count > 0 or context.paused_request_count == 0, (
            f"{context.paused_request_count} paused requests and none active; "
            f"allocatable blocks {allocator.get_allocatable_count()}"
        )

    for request_id in (0, 1):
        engine._add_request(
            make_request(request_id, decode_prompt_length, decode_tokens_to_generate)
        )
    # Let both decode requests finish prefill before the long prompt arrives.
    for _ in range(4):
        step()
    assert context.total_request_count == 2 and context.paused_request_count == 0
    engine._add_request(make_request(2, chunked_prompt_length, chunked_tokens_to_generate))

    saw_stall = False
    for _ in range(2000):
        if not engine.has_unfinished_requests():
            break
        step()
        # The stall shape: a chunked prefill parked between chunks with no free block.
        if context.chunked_prefill_request_id != -1 and allocator.get_allocatable_count() == 0:
            saw_stall = True
    assert saw_stall, "the chunked prefill never ran the pool dry; the test is vacuous"
    assert not engine.has_unfinished_requests(), "the engine stopped making progress"

    assert engine.evicted_request_count > 0
    assert sorted(request.request_id for request in finished_requests) == [0, 1, 2]
    for request in finished_requests:
        assert request.status == Status.COMPLETED
        expected = (
            chunked_tokens_to_generate if request.request_id == 2 else decode_tokens_to_generate
        )
        assert len(request.generated_tokens) == expected
    assert allocator.get_total_used() == 0
    assert context.total_request_count == 0 and context.paused_request_count == 0
    return env


@dataclass
class DynamicEngineTestEnv:
    """Test environment, including requests and engine."""

    config: DynamicEngineTestConfig
    requests: List[DynamicInferenceRequest]
    engine: DynamicInferenceEngine
    mem_usage: dict = field(
        default_factory=lambda: {"start": None, "end": None, "suspend_resume": {}}
    )


class DynamicInferenceEngineTestBase:

    @staticmethod
    def _assert_inference_cuda_graphs_disabled(env) -> None:
        model = env.engine.controller.inference_wrapped_model.model
        assert env.engine.cuda_graph_impl == "full_iteration"
        assert env.engine.inference_cuda_graph_scope == InferenceCudaGraphScope.none
        assert env.engine.capture_stats is None
        assert not hasattr(model, 'cudagraph_manager')
        assert not hasattr(model.decoder, 'cudagraph_manager')
        for layer in model.decoder.layers:
            assert not hasattr(layer, 'cudagraph_manager')

    @staticmethod
    def _cuda_graph_batch_dimension_signature(env) -> List[Tuple[int, int, int]]:
        return [
            (dim.token_count, dim.prefill_req_count, dim.decode_req_count)
            for dim in env.engine.context.cuda_graph_batch_dimensions_list
        ]

    @classmethod
    def _build_requests(cls, test_config: DynamicEngineTestConfig) -> List[DynamicInferenceRequest]:

        requests = []
        for request_id in range(test_config.num_requests):

            # Prompt length.
            if test_config.min_prompt_length == test_config.max_prompt_length:
                prompt_length = test_config.min_prompt_length
            else:
                prompt_length = random.randint(
                    test_config.min_prompt_length, test_config.max_prompt_length
                )

            num_tokens_to_generate = test_config.num_tokens_to_generate
            num_tokens_total = test_config.num_tokens_total

            if test_config.use_fixed_output_lengths:
                if num_tokens_to_generate is not None:
                    num_tokens_to_generate = random.randint(
                        1, test_config.max_sequence_length - prompt_length
                    )
                else:
                    num_tokens_total = random.randint(
                        prompt_length + 1, test_config.max_sequence_length
                    )

            sampling_params = SamplingParams(
                num_tokens_to_generate=num_tokens_to_generate,
                termination_id=(
                    -1 if test_config.use_fixed_output_lengths else test_config.vocab_size - 1
                ),
                return_log_probs=test_config.return_log_probs,
                top_n_logprobs=test_config.top_n_logprobs,
                skip_prompt_log_probs=test_config.skip_prompt_log_probs,
                temperature=test_config.temperature,
                top_k=test_config.top_k,
                top_p=test_config.top_p,
            )
            if not hasattr(sampling_params, "num_tokens_total"):
                # Remove this if statement branch in megatron-core 0.16
                sampling_params.add_attributes({"num_tokens_total": num_tokens_total})
            else:
                sampling_params.num_tokens_total = num_tokens_total

            # Request.
            prompt_tokens = torch.randint(
                0,
                test_config.vocab_size - 1,
                (prompt_length,),
                dtype=torch.int64,
                device=torch.cuda.current_device(),
            )
            request = DynamicInferenceRequest(
                request_id=request_id, prompt_tokens=prompt_tokens, sampling_params=sampling_params
            )
            requests.append(request)

        return requests

    @classmethod
    def _build_inference_context(
        cls,
        test_config: DynamicEngineTestConfig,
        transformer_config: TransformerConfig,
        requests: List[DynamicInferenceRequest],
        mamba_inference_state_config: Optional[MambaInferenceStateConfig] = None,
    ):
        """The inference context manages the KV cache and other inference state."""

        # Inference context.
        context = DynamicInferenceContext(
            model_config=transformer_config,
            inference_config=InferenceConfig(
                max_sequence_length=test_config.max_sequence_length,
                num_cuda_graphs=test_config.num_cuda_graphs,
                cuda_graph_mixed_prefill_count=test_config.cuda_graph_mixed_prefill_count,
                cuda_graph_sizing_distribution=test_config.cuda_graph_sizing_distribution,
                cuda_graph_max_tokens=test_config.cuda_graph_max_tokens,
                use_cuda_graphs_for_non_decode_steps=(
                    test_config.use_cuda_graphs_for_non_decode_steps
                ),
                cuda_graph_all_prefills=test_config.cuda_graph_all_prefills,
                buffer_size_gb=test_config.context_buffer_size_gb,
                paused_buffer_size_gb=test_config.context_paused_buffer_size_gb,
                block_size_tokens=test_config.context_block_size_tokens,
                max_requests=test_config.context_max_requests,
                max_tokens=test_config.context_max_tokens,
                mamba_inference_state_config=mamba_inference_state_config,
                materialize_only_last_token_logits=test_config.materialize_only_last_token_logits,
                kv_cache_management_mode=KVCacheManagementMode(
                    test_config.kv_cache_management_mode
                ),
                kv_transport_backend=test_config.kv_transport_backend,
                static_kv_memory_pointers=test_config.static_kv_memory_pointers,
                enable_chunked_prefill=test_config.enable_chunked_prefill,
                enable_prefix_caching=test_config.enable_prefix_caching,
                prefix_caching_mamba_gb=test_config.prefix_caching_mamba_gb,
                prefix_caching_eviction_policy=test_config.prefix_caching_eviction_policy,
                use_flashinfer_fused_rope=test_config.use_flashinfer_fused_rope,
                # this is for compatibility with the LTS environment
                unified_memory_level=0,  # unit tests currently broken with UVM
                allow_stale_multimodal_embeddings=(test_config.allow_stale_multimodal_embeddings),
                track_generated_token_events=test_config.track_generated_token_events,
                track_paused_request_events=test_config.track_paused_request_events,
                num_speculative_tokens=test_config.num_speculative_tokens,
                mamba_replay_ssm=test_config.mamba_replay_ssm,
                mamba_replay_buffer_len=test_config.mamba_replay_buffer_len,
                sampling_backend=test_config.sampling_backend,
                offset_sampling_seed_by_dp_rank=test_config.offset_sampling_seed_by_dp_rank,
                async_sched_mode=test_config.async_sched_mode,
                logprobs_mode=test_config.logprobs_mode,
                request_metadata_types=test_config.request_metadata_types,
                gc_mode=test_config.gc_mode,
                start_suspended=test_config.start_suspended,
            ),
        )

        return context

    @classmethod
    @torch.inference_mode()
    def _build_test_env(cls, test_config, engine_cls=None):
        clear_nvte_env_vars()
        set_rounder(4)

        # Random state.
        random.seed(test_config.random_seed)
        torch.manual_seed(test_config.random_seed)
        model_parallel_cuda_manual_seed(
            seed=test_config.random_seed,
            inference_rng_tracker=True,
            use_cudagraphable_rng=False,
            force_reset_rng=True,
        )

        # Requests.
        requests = cls._build_requests(test_config)
        effective_cuda_graph_impl = test_config.cuda_graph_impl
        if effective_cuda_graph_impl is None:
            effective_cuda_graph_impl = (
                "local"
                if test_config.num_cuda_graphs is not None and test_config.force_build_cuda_graphs
                else "none"
            )
        # A test may set the expert count. Otherwise an MoE layer spec or EP > 1 gets at least
        # two experts, one per EP rank.
        num_moe_experts = test_config.num_moe_experts
        if num_moe_experts is None and (
            test_config.use_moe_layer_spec or test_config.expert_model_parallel_size > 1
        ):
            num_moe_experts = max(2, test_config.expert_model_parallel_size)
        # Grouped GEMM follows the test, else the Transformer Engine MoE spec's grouped experts.
        moe_grouped_gemm = test_config.moe_grouped_gemm
        if moe_grouped_gemm is None:
            moe_grouped_gemm = (
                test_config.use_moe_layer_spec
                and test_config.transformer_impl == "transformer_engine"
            )

        if test_config.model_provider in ("gpt", "vlm"):
            # Transformer config.
            quant_recipe = None
            if (
                test_config.fp8
                and test_config.fp8_recipe == "mxfp8"
                and test_config.transformer_impl == "inference_optimized"
                and num_moe_experts is not None
            ):
                from megatron.core.quantization.quant_config import RecipeConfig

                quant_recipe = RecipeConfig.from_config_dict(
                    {
                        "configs": {
                            "bf16": {
                                "transformer_engine_config_type": "TEQuantizationParams",
                                "training_recipe": {"override_quantized_autocast": True},
                            },
                            "mxfp8": {
                                "transformer_engine_config_type": "TEQuantizationParams",
                                "training_recipe": {
                                    "fp8_quantization_recipe": "mxfp8",
                                    "override_quantized_autocast": True,
                                },
                            },
                        },
                        "matchers": {
                            "routed_experts": {
                                "type": "glob",
                                "pattern": "*mlp.experts.linear_fc*",
                                "config": "mxfp8",
                                "enabled": True,
                            },
                            "dense_layers": {
                                "type": "glob",
                                "pattern": "*",
                                "config": "bf16",
                                "enabled": True,
                            },
                        },
                    }
                )
            transformer_config = TransformerConfig(
                params_dtype=torch.bfloat16,
                flash_attention_version=test_config.flash_attention_version,
                num_layers=4,
                mtp_num_layers=test_config.mtp_num_layers,
                mtp_use_repeated_layer=test_config.mtp_use_repeated_layer,
                moe_pad_experts_for_cuda_graph_inference=(
                    test_config.moe_pad_experts_for_cuda_graph_inference
                ),
                # An explicit `moe_router_dtype` on the test config wins; otherwise fall back to
                # fp32 for inference-optimized MoE, which `TransformerConfig.__post_init__`
                # requires (it raises otherwise). Scenarios such as the async-scheduling
                # "topology:ep" pair rely on that fallback instead of setting the field.
                moe_router_dtype=(
                    test_config.moe_router_dtype
                    if test_config.moe_router_dtype is not None
                    else (
                        "fp32"
                        if test_config.transformer_impl == "inference_optimized"
                        and num_moe_experts is not None
                        else None
                    )
                ),
                hidden_size=(
                    test_config.hidden_size
                    if test_config.hidden_size is not None
                    else (128 if test_config.fp8 else 32)
                ),
                num_attention_heads=4,
                use_cpu_initialization=True,
                cuda_graph_impl=effective_cuda_graph_impl,
                inference_rng_tracker=True,
                tensor_model_parallel_size=test_config.tensor_model_parallel_size,
                pipeline_model_parallel_size=test_config.pipeline_model_parallel_size,
                expert_model_parallel_size=test_config.expert_model_parallel_size,
                expert_tensor_parallel_size=test_config.expert_tensor_parallel_size,
                num_moe_experts=num_moe_experts,
                moe_grouped_gemm=moe_grouped_gemm,
                moe_router_pre_softmax=test_config.moe_router_pre_softmax,
                moe_token_dispatcher_type=test_config.moe_token_dispatcher_type,
                sequence_parallel=test_config.sequence_parallel,
                pipeline_dtype=torch.bfloat16,
                add_bias_linear=test_config.expert_model_parallel_size == 1
                and not (test_config.transformer_impl == "inference_optimized"),
                fp8="hybrid" if test_config.fp8 else None,
                fp8_recipe=test_config.fp8_recipe if test_config.fp8 else None,
                fp8_param=test_config.fp8 and test_config.fp8_recipe == "mxfp8",
                quant_recipe=quant_recipe,
                attention_backend=(
                    AttnBackend.flash if test_config.batch_invariant_mode else AttnBackend.auto
                ),
                attention_dropout=0.0 if test_config.batch_invariant_mode else 0.1,
                batch_invariant_mode=test_config.batch_invariant_mode,
                batch_invariant_backend=test_config.batch_invariant_backend,
                inference_sampling_seed=test_config.random_seed,
                cuda_graph_warmup_steps=test_config.cuda_graph_warmup_steps,
                cuda_graph_modules=test_config.cuda_graph_modules,
                inference_cuda_graph_scope=(
                    test_config.inference_cuda_graph_scope
                    if test_config.num_cuda_graphs is not None
                    and test_config.force_build_cuda_graphs
                    else InferenceCudaGraphScope.none
                ),
                transformer_impl=test_config.transformer_impl,
                inference_grouped_gemm_backend=test_config.inference_grouped_gemm_backend,
                inference_moe_nvfp4_recipe=test_config.inference_moe_nvfp4_recipe,
                activation_func=(
                    squared_relu
                    if test_config.transformer_impl == "inference_optimized"
                    and num_moe_experts is not None
                    else torch.nn.functional.gelu
                ),
                inference_moe_token_dispatcher_type=(
                    test_config.inference_moe_token_dispatcher_type
                ),
                moe_enable_routing_replay=test_config.moe_enable_routing_replay,
                moe_router_topk=test_config.moe_router_topk,
                moe_router_score_function=test_config.moe_router_score_function,
                moe_apply_probs_on_input=test_config.moe_apply_probs_on_input,
                moe_latent_size=test_config.moe_latent_size,
                moe_use_norm_before_up_proj=test_config.moe_use_norm_before_up_proj,
                normalization=(
                    "RMSNorm"
                    if test_config.transformer_impl == "inference_optimized"
                    else test_config.normalization
                ),
                softmax_type=test_config.softmax_type,
                # inference optimized currently only supports RMS Norm
                window_size=test_config.window_size,
                window_attn_skip_freq=test_config.window_attn_skip_freq,
            )
            # Layer-spec factories do not receive TransformerConfig. Forward num_moe_experts
            # explicitly for MoE test cases so they build MoE layers instead of a dense MLP.
            num_experts = (
                transformer_config.num_moe_experts if test_config.use_moe_layer_spec else None
            )
            # Pass moe_grouped_gemm only when a test sets it, so a test that patches a spec
            # factory with its own default (test_disagg_moe_pairwise) keeps that default.
            spec_kwargs = {}
            if test_config.moe_grouped_gemm is not None:
                spec_kwargs["moe_grouped_gemm"] = test_config.moe_grouped_gemm
            if test_config.transformer_impl == "inference_optimized":
                layer_spec = get_gpt_layer_with_inference_spec(
                    num_experts=num_experts, **spec_kwargs
                )
            elif test_config.fp8 or test_config.transformer_impl == "transformer_engine":
                layer_spec = get_gpt_layer_with_transformer_engine_spec(
                    num_experts=num_experts, **spec_kwargs
                )
            elif test_config.transformer_impl == "local":
                layer_spec = get_gpt_layer_local_spec(
                    num_experts=num_experts,
                    normalization=transformer_config.normalization,
                    **spec_kwargs,
                )

            # MTP block spec (needed for speculative decoding).
            mtp_block_spec = None
            if test_config.mtp_num_layers > 0:
                use_te = test_config.fp8 or test_config.transformer_impl == "transformer_engine"
                mtp_block_spec = get_gpt_mtp_block_spec(
                    config=transformer_config, spec=layer_spec, use_transformer_engine=use_te
                )

            # GPT model.
            if test_config.model_provider == "gpt":
                model = GPTModel(
                    config=transformer_config,
                    transformer_layer_spec=layer_spec,
                    vocab_size=test_config.vocab_size,
                    max_sequence_length=test_config.max_sequence_length,
                    parallel_output=True,
                    pre_process=parallel_state.is_pipeline_first_stage(),
                    post_process=parallel_state.is_pipeline_last_stage(),
                    mtp_block_spec=mtp_block_spec,
                    position_embedding_type=test_config.position_embedding_type,
                    pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
                ).cuda()
            else:
                transformer_config.language_model_type = "dummy"
                language_submodules = get_gpt_layer_local_submodules()
                language_spec = ModuleSpec(module=TransformerLayer, submodules=language_submodules)
                projection_spec = copy.deepcopy(get_submodules(language_submodules.mlp))
                assert isinstance(projection_spec, MLPSubmodules)
                vision_config = TransformerConfig(
                    num_layers=1,
                    hidden_size=16,
                    num_attention_heads=2,
                    use_cpu_initialization=True,
                    params_dtype=torch.bfloat16,
                )
                vision_config.vision_model_type = "clip"
                projection_config = TransformerConfig(
                    num_layers=1,
                    hidden_size=transformer_config.hidden_size,
                    ffn_hidden_size=32,
                    num_attention_heads=1,
                    use_cpu_initialization=True,
                    params_dtype=torch.bfloat16,
                )
                model = LLaVAModel(
                    language_transformer_config=transformer_config,
                    language_transformer_layer_spec=language_spec,
                    language_vocab_size=test_config.vocab_size,
                    language_max_sequence_length=test_config.max_sequence_length,
                    vision_transformer_config=vision_config,
                    vision_transformer_layer_spec=language_spec,
                    drop_vision_class_token=False,
                    vision_projection_config=projection_config,
                    vision_projection_layer_spec=projection_spec,
                    add_encoder=False,
                    image_token_index=-200,
                ).cuda()
        elif test_config.model_provider == "hybrid":
            is_gdn = test_config.ssm_mixer == "gdn"
            pp_size = test_config.pipeline_model_parallel_size
            # Transformer config.
            transformer_config = TransformerConfig(
                params_dtype=torch.bfloat16,
                flash_attention_version=test_config.flash_attention_version,
                num_layers=(
                    3 if pp_size == 1 else 6
                ),  # 1 Mamba layer, 1 attention layer, 1 MLP layer
                mtp_num_layers=test_config.mtp_num_layers,
                mtp_use_repeated_layer=test_config.mtp_use_repeated_layer,
                moe_pad_experts_for_cuda_graph_inference=(
                    test_config.moe_pad_experts_for_cuda_graph_inference
                ),
                moe_router_dtype=(
                    test_config.moe_router_dtype
                    if test_config.moe_router_dtype is not None
                    else (
                        "fp32"
                        if test_config.transformer_impl == "inference_optimized"
                        and test_config.use_moe_layer_spec
                        else None
                    )
                ),
                hidden_size=256,  # The Mamba layer places several constraints on this
                **hybrid_mixer_kwargs(test_config.ssm_mixer),
                num_attention_heads=16,
                linear_conv_kernel_dim=4,
                linear_key_head_dim=32,
                linear_value_head_dim=64,
                linear_num_key_heads=4,
                linear_num_value_heads=8,
                use_cpu_initialization=True,
                cuda_graph_impl=effective_cuda_graph_impl,
                inference_rng_tracker=True,
                tensor_model_parallel_size=test_config.tensor_model_parallel_size,
                pipeline_model_parallel_size=pp_size,
                expert_model_parallel_size=test_config.expert_model_parallel_size,
                expert_tensor_parallel_size=test_config.expert_tensor_parallel_size,
                num_moe_experts=num_moe_experts,
                # Unset keeps the config's default. Tests may patch TransformerConfig with a
                # partial, so the builder reads no class attribute here.
                **(
                    {}
                    if test_config.moe_grouped_gemm is None
                    else {"moe_grouped_gemm": test_config.moe_grouped_gemm}
                ),
                moe_token_dispatcher_type=test_config.moe_token_dispatcher_type,
                sequence_parallel=test_config.sequence_parallel,
                pipeline_dtype=torch.bfloat16,
                add_bias_linear=test_config.expert_model_parallel_size == 1
                and not (test_config.transformer_impl == "inference_optimized"),
                fp8="hybrid" if test_config.fp8 else None,
                fp8_recipe=test_config.fp8_recipe if test_config.fp8 else None,
                fp8_param=test_config.fp8 and test_config.fp8_recipe == "mxfp8",
                attention_backend=(
                    AttnBackend.flash if test_config.batch_invariant_mode else AttnBackend.auto
                ),
                attention_dropout=0.0 if test_config.batch_invariant_mode else 0.1,
                batch_invariant_mode=test_config.batch_invariant_mode,
                batch_invariant_backend=test_config.batch_invariant_backend,
                inference_sampling_seed=test_config.random_seed,
                cuda_graph_warmup_steps=test_config.cuda_graph_warmup_steps,
                cuda_graph_modules=test_config.cuda_graph_modules,
                inference_cuda_graph_scope=(
                    test_config.inference_cuda_graph_scope
                    if test_config.num_cuda_graphs is not None
                    and test_config.force_build_cuda_graphs
                    else InferenceCudaGraphScope.none
                ),
                transformer_impl=test_config.transformer_impl,
                inference_grouped_gemm_backend=test_config.inference_grouped_gemm_backend,
                inference_moe_token_dispatcher_type=(
                    test_config.inference_moe_token_dispatcher_type
                ),
                moe_enable_routing_replay=test_config.moe_enable_routing_replay,
                moe_num_hash_layers=test_config.moe_num_hash_layers,
                hash_moe_vocab_size=(
                    test_config.vocab_size if test_config.moe_num_hash_layers else None
                ),
                normalization=(
                    "RMSNorm"
                    if is_gdn or test_config.transformer_impl == "inference_optimized"
                    else "LayerNorm"
                ),
                layernorm_zero_centered_gamma=is_gdn
                and test_config.transformer_impl != "inference_optimized",
                gated_linear_unit=is_gdn and test_config.use_moe_layer_spec,
                activation_func=(
                    squared_relu
                    if test_config.transformer_impl == "inference_optimized"
                    and test_config.use_moe_layer_spec
                    and not is_gdn
                    else (F.silu if is_gdn else F.gelu)
                ),
                is_hybrid_model=True,  # Needs to be set for correct out_proj init
            )

            # Hybrid model.
            # When MTP layers are configured, append their depth sections
            # to the hybrid layer pattern so the model creates MTP blocks.
            mtp_suffix = ("/" + test_config.mtp_layer_pattern) * test_config.mtp_num_layers
            recurrent_symbol = "G" if is_gdn else "M"
            feedforward_symbol = "E" if test_config.use_moe_layer_spec else "-"
            if pp_size == 1:
                mamba_pattern = recurrent_symbol + "*" + feedforward_symbol + mtp_suffix
            else:
                stage_pattern = recurrent_symbol + "*" + feedforward_symbol
                mamba_pattern = stage_pattern + "|" + stage_pattern + mtp_suffix
            model = HybridModel(
                config=transformer_config,
                hybrid_stack_spec=hybrid_stack_spec_for(
                    test_config.ssm_mixer,
                    inference_optimized=test_config.use_moe_layer_spec
                    and test_config.transformer_impl == "inference_optimized",
                ),
                vocab_size=test_config.vocab_size,
                max_sequence_length=test_config.max_sequence_length,
                parallel_output=True,
                hybrid_layer_pattern=mamba_pattern,
                pre_process=parallel_state.is_pipeline_first_stage(),
                post_process=parallel_state.is_pipeline_last_stage(),
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            ).cuda()
        elif test_config.model_provider == "vlm_encoder":
            assert test_config.tensor_model_parallel_size == 1
            assert test_config.pipeline_model_parallel_size == 1
            transformer_config = TransformerConfig(
                params_dtype=torch.bfloat16,
                num_layers=2,
                hidden_size=64,
                num_attention_heads=4,
                use_cpu_initialization=True,
                inference_rng_tracker=True,
                pipeline_dtype=torch.bfloat16,
                inference_sampling_seed=test_config.random_seed,
                transformer_impl="transformer_engine",
            )
            vision_config = TransformerConfig(
                params_dtype=torch.bfloat16,
                num_layers=1,
                hidden_size=16,
                num_attention_heads=2,
                use_cpu_initialization=True,
                transformer_impl="transformer_engine",
            )
            projection_config = TransformerConfig(
                params_dtype=torch.bfloat16,
                num_layers=1,
                hidden_size=64,
                ffn_hidden_size=32,
                num_attention_heads=1,
                use_cpu_initialization=True,
                transformer_impl="local",
            )
            language_layer_spec = get_gpt_layer_with_transformer_engine_spec()
            projection_submodules = deepcopy(get_submodules(get_gpt_layer_local_submodules().mlp))
            assert isinstance(projection_submodules, MLPSubmodules)
            transformer_config.language_model_type = "dummy"
            vision_config.vision_model_type = "radio"
            model = LLaVAModel(
                language_transformer_config=transformer_config,
                language_transformer_layer_spec=language_layer_spec,
                language_vocab_size=test_config.vocab_size,
                language_max_sequence_length=test_config.max_sequence_length,
                vision_transformer_config=vision_config,
                vision_transformer_layer_spec=deepcopy(language_layer_spec),
                drop_vision_class_token=True,
                vision_projection_config=projection_config,
                vision_projection_layer_spec=projection_submodules,
                img_h=28,
                img_w=28,
                patch_dim=14,
                dynamic_resolution=True,
                class_token_len=0,
                radio_disable_cpe=True,
            ).cuda()
        else:
            raise ValueError(f"Invalid model provider {test_config.model_provider}")

        is_mxfp8_scenario = test_config.fp8 and test_config.fp8_recipe == "mxfp8"
        if is_mxfp8_scenario:
            from megatron.core.inference.quantization.utils import _has_mxfp8_storage

        for param in model.parameters():
            if not (is_mxfp8_scenario and _has_mxfp8_storage(param)):
                param.data = param.data.to(transformer_config.params_dtype)
            if test_config.zero_model_parameters:
                param.data.zero_()

        if (
            test_config.transformer_impl == "inference_optimized"
            and test_config.fp8
            and test_config.fp8_recipe == "mxfp8"
        ):
            from megatron.core.inference.quantization.utils import (
                quantize_model_to_mxfp8,
                resolve_mxfp8_backend,
            )

            quantize_model_to_mxfp8(
                model,
                backend=resolve_mxfp8_backend(transformer_config.inference_grouped_gemm_backend),
            )

        model.eval()

        mamba_inference_state_config = MambaInferenceStateConfig.from_model(model)

        # Inference context.
        inference_context = cls._build_inference_context(
            test_config=test_config,
            transformer_config=transformer_config,
            requests=requests,
            mamba_inference_state_config=mamba_inference_state_config,
        )

        # Inference model wrapper.
        inference_wrapped_model = (
            VLMInferenceWrapper(model, inference_context)
            if test_config.model_provider in ("vlm", "vlm_encoder")
            else GPTInferenceWrapper(model, inference_context)
        )

        # Note: the following is taken from AbstractModelInferenceWrapper.prep_model_for_inference().
        inference_wrapped_model.model_is_pipeline_parallel = not (
            parallel_state.is_pipeline_first_stage() and parallel_state.is_pipeline_last_stage()
        )

        # Text generation controller.
        tokenizer = types.SimpleNamespace(
            vocab_size=test_config.vocab_size,
            unk_token_id=0,
            detokenize=lambda tokens, **_kwargs: "".join(f"<{token}>" for token in tokens),
            convert_tokens_to_ids=lambda token: 98 if token == "<image>" else 0,
        )
        text_generation_controller = TextGenerationController(
            inference_wrapped_model=inference_wrapped_model, tokenizer=tokenizer
        )

        delete_cuda_graphs()

        # Inference engine. Resolve the default at call time so real_engine's patch of this
        # module applies.
        engine_cls = engine_cls or test_config.engine_cls or DynamicInferenceEngine
        if test_config.defer_cuda_graph_creation:
            with mock.patch.object(
                engine_cls, "create_cuda_graphs", autospec=True, return_value=None
            ):
                engine = engine_cls(text_generation_controller, inference_context)
        else:
            engine = engine_cls(text_generation_controller, inference_context)

        # Test env.
        env = DynamicEngineTestEnv(config=test_config, requests=requests, engine=engine)

        return env

    @classmethod
    @torch.inference_mode()
    def _run_step(cls, env):
        set_rounder(4)
        # Step inference engine (i.e., generate one token per request).
        # It's safe to use request 0's sampling params here because
        # the only thing that differs between requests is num_tokens_to_generate,
        # and engine.async_step() doesn't use this sampling param's
        # num_tokens_to_generate.
        result = env.engine.step_modern()

        # Suspend + resume.
        if (
            env.config.suspend_resume_interval is not None
            and env.engine.context.step_count % env.config.suspend_resume_interval == 0
        ):
            suspend_resume_mems = {}
            suspend_resume_mems["start"] = torch.cuda.memory_stats()
            env.engine.suspend()  # suspend.
            suspend_resume_mems["mid"] = torch.cuda.memory_stats()
            env.engine.resume()  # resume.
            suspend_resume_mems["end"] = torch.cuda.memory_stats()
            env.mem_usage["suspend_resume"][env.engine.context.step_count] = suspend_resume_mems

        # Nothing done?
        finished_requests = result["finished_requests"]
        if len(finished_requests) == 0:
            return

        # Append output tokens.
        for finished_request in finished_requests:
            request = env.requests[finished_request.request_id]
            request.output = finished_request.generated_tokens
            request.status = finished_request.status

    @classmethod
    @torch.inference_mode()
    def _run_test(cls, **test_config_kwargs):
        # Test environment.
        test_config = DynamicEngineTestConfig(**test_config_kwargs)
        env = cls._build_test_env(test_config)
        if test_config.start_suspended:
            # Nothing weight-dependent may have run yet: the first resume() captures and enters
            # gc_mode. The events match a pause() then suspend(), so pause/stop return before it.
            engine = env.engine
            assert engine.state == EngineState.SUSPENDED
            assert engine.capture_stats is None
            assert not engine.context.is_tensor_state_allocated
            assert not DeferredFullGC.is_active()
            assert not InferenceMode.is_active()
            assert not engine._state_events[EngineState.RUNNING].is_set()
            assert engine._state_events[EngineState.PAUSED].is_set()
            assert engine._state_events[EngineState.SUSPENDED].is_set()
            engine.resume()
            assert engine.state == EngineState.RUNNING
            assert InferenceMode.is_active()
            assert DeferredFullGC.is_active() == (test_config.gc_mode != "default")

        # Add requests to engine.
        env.mem_usage["start"] = torch.cuda.memory_stats()
        for request in tqdm(env.requests, "add requests"):

            # Add request.
            env.engine._add_request(request)
            request.state = "pending"

            # Insert gap steps between adding requests.
            for _ in range(test_config.num_gap_steps):
                cls._run_step(env)

        # Step engine until finished.
        while True:
            # Run at least one step to collect failed requests.
            cls._run_step(env)
            if not env.engine.has_unfinished_requests():
                break

        # Validate all requests finished.
        for request in env.requests:
            assert request.status in (
                Status.COMPLETED,
                Status.FAILED,
            ), f"request.status == '{request.status}'."

            num_tokens_to_generate = request.sampling_params.num_tokens_to_generate
            num_tokens_total = request.sampling_params.num_tokens_total
            num_tokens_expected = (
                num_tokens_to_generate
                if num_tokens_total is None
                else num_tokens_total - len(request.prompt_tokens)
            )

            # Validate the output length only if suspend_resume_interval is None.
            # If it is not None, then the output length could be anything in the
            # range [1, num_tokens_to_generate].
            if test_config.suspend_resume_interval is None:
                assert (
                    (num_tokens_to_generate is None and num_tokens_total is None)
                    or len(request.generated_tokens) <= num_tokens_expected
                    or request.status == Status.FAILED
                ), (
                    f"Request {request.request_id} expected to generate {num_tokens_to_generate} "
                    f"tokens but generated {len(request.generated_tokens)}"
                )
        env.mem_usage["end"] = torch.cuda.memory_stats()

        return env


def _make_prefix_cached_request_for_checkpoint(request_id: int) -> DynamicInferenceRequest:
    """Build a request whose generated tokens complete one additional cache block."""
    return DynamicInferenceRequest(
        request_id=request_id,
        prompt_tokens=torch.tensor([1, 2, 3, 4], dtype=torch.int64),
        sampling_params=SamplingParams(num_tokens_to_generate=6, termination_id=-1),
        generated_tokens=[5, 6],
        block_size_tokens=2,
        enable_prefix_caching=True,
    )


def _assert_prefix_cache_checkpoint(
    original: DynamicInferenceRequest, checkpointed: DynamicInferenceRequest
) -> None:
    """Verify a checkpoint retained config and rehashed its expanded prompt."""
    expected_prompt = torch.cat(
        (original.prompt_tokens, original.prompt_tokens.new_tensor(original.generated_tokens))
    )
    expected_hashes = compute_block_hashes_batched(expected_prompt, original.block_size_tokens)

    assert checkpointed.enable_prefix_caching is True
    assert checkpointed.block_size_tokens == original.block_size_tokens
    assert torch.equal(checkpointed.prompt_tokens, expected_prompt)
    assert torch.equal(checkpointed.remaining_prompt_tokens, expected_prompt)
    assert checkpointed.precomputed_block_hashes == expected_hashes
    assert len(checkpointed.precomputed_block_hashes) == len(original.precomputed_block_hashes) + 1


def test_post_process_eviction_requeues_prefix_cached_request_with_fresh_hashes():
    """Eviction must checkpoint and requeue a prefix-enabled request without losing its config."""
    request = _make_prefix_cached_request_for_checkpoint(request_id=17)
    record = DynamicInferenceRequestRecord.from_request(request)
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine.context = types.SimpleNamespace(
        chunked_prefill_request_id=-1, kv_block_allocator=types.SimpleNamespace()
    )
    engine.requests = {request.request_id: types.SimpleNamespace(record=record)}
    engine.waiting_request_ids = deque()
    engine.finished_request_count = 0
    engine.evicted_request_count = 0
    engine.track_generated_token_events = False
    engine.num_speculative_tokens = 0
    engine.stop_word_being_finished_ids = set()

    active_request_ids, finished_requests = engine.post_process_requests(
        request_ids=torch.empty(0, dtype=torch.int64),
        finished_request_ids=torch.empty(0, dtype=torch.int64),
        evict_request_ids=torch.tensor([request.request_id], dtype=torch.int64),
        step_time=0.0,
        sample=torch.empty(0, dtype=torch.int64),
        accepted_tokens=None,
        log_probs=[],
        consumed_chunked_prefill_request_id=-1,
    )

    assert active_request_ids == []
    assert finished_requests == []
    assert list(engine.waiting_request_ids) == [request.request_id]
    assert len(record.requests) == 2
    _assert_prefix_cache_checkpoint(request, engine.get_request(request.request_id))


def test_post_process_zero_token_handoff_keeps_resume_log_prob():
    request = DynamicInferenceRequest(
        request_id=17,
        prompt_tokens=torch.tensor([1, 2, 3, 4], dtype=torch.int64),
        sampling_params=SamplingParams(
            num_tokens_to_generate=0,
            termination_id=-1,
            return_log_probs=True,
            skip_prompt_log_probs=True,
            do_kv_handoff=True,
        ),
    )
    future = mock.Mock()
    future.done.return_value = False
    entry = types.SimpleNamespace(
        record=DynamicInferenceRequestRecord.from_request(request), future=future
    )
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine.context = types.SimpleNamespace(
        kv_block_allocator=types.SimpleNamespace(), remove_vlm_request_data=mock.Mock()
    )
    engine.requests = {request.request_id: entry}
    engine.finished_request_count = 0
    engine.evicted_request_count = 0
    engine.track_generated_token_events = False
    engine.num_speculative_tokens = 0
    engine.stop_word_being_finished_ids = set()
    engine._prepare_handoff_metadata_batch = mock.Mock(return_value={request.request_id: "meta"})
    engine._capture_handoff_meta = mock.Mock()

    active_request_ids, finished_requests = engine.post_process_requests(
        request_ids=torch.tensor([request.request_id], dtype=torch.int64),
        finished_request_ids=torch.tensor([request.request_id], dtype=torch.int64),
        evict_request_ids=torch.empty(0, dtype=torch.int64),
        step_time=0.0,
        sample=torch.tensor([99], dtype=torch.int64),
        accepted_tokens=None,
        log_probs=[[-0.25]],
        consumed_chunked_prefill_request_id=-1,
        finished_handoff_block_ids={request.request_id: [10]},
        finished_handoff_decode_tokens={request.request_id: [99]},
    )

    assert active_request_ids == []
    assert len(finished_requests) == 1
    finished_request = finished_requests[0]
    assert finished_request.generated_tokens == []
    assert not finished_request.generated_log_probs
    assert engine._prepare_handoff_metadata_batch.call_args.args[2] == {request.request_id: [-0.25]}
    engine._capture_handoff_meta.assert_called_once_with(request, "meta")
    future.set_result.assert_called_once_with(finished_request)


@pytest.mark.asyncio
async def test_completion_merges_after_final_scores_and_reuses_failed_result():
    """Normal and failed completion each expose their one future-owned flat request."""
    request = DynamicInferenceRequest(
        request_id=41,
        prompt_tokens=torch.tensor([1, 2]),
        sampling_params=SamplingParams(
            num_tokens_to_generate=3,
            termination_id=-1,
            return_log_probs=True,
            skip_prompt_log_probs=True,
            top_n_logprobs=2,
        ),
        generated_tokens=[10, 11],
    )
    request.add_event_add_engine()
    record = DynamicInferenceRequestRecord.from_request(request)
    record.checkpoint()
    request = record[-1]
    future = asyncio.get_running_loop().create_future()
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine.requests = {41: types.SimpleNamespace(record=record, future=future)}
    engine.context = types.SimpleNamespace(
        kv_block_allocator=types.SimpleNamespace(), remove_vlm_request_data=mock.Mock()
    )
    engine.controller = types.SimpleNamespace(
        tokenizer=types.SimpleNamespace(
            detokenize=lambda tokens: f"<{','.join(str(token) for token in tokens)}>"
        ),
        terminating_token_ids=mock.Mock(return_value=frozenset()),
    )
    engine.finished_request_count = 0
    engine.evicted_request_count = 0
    engine.track_generated_token_events = False
    engine.num_speculative_tokens = 0
    engine.stop_word_being_finished_ids = set()
    engine.stop_word_finished_request_ids = set()
    engine.local_metadata_ledger_enabled = False

    with mock.patch.object(record, "merge", wraps=record.merge) as merge:
        active_ids, finished_requests = engine.post_process_requests(
            request_ids=torch.tensor([41]),
            finished_request_ids=torch.tensor([41]),
            evict_request_ids=torch.empty(0, dtype=torch.int64),
            step_time=0.25,
            sample=torch.tensor([12]),
            accepted_tokens=None,
            log_probs=[[-0.25]],
            consumed_chunked_prefill_request_id=-1,
            top_n_logprobs={0: [(torch.tensor([-0.25, -1.0]), torch.tensor([12, 13]))]},
        )

    finished = finished_requests[0]
    assert active_ids == []
    assert merge.call_count == 1
    assert future.result() is finished
    assert finished.finish_reason == "length"
    engine.controller.terminating_token_ids.assert_called_with(-1, stop_token_ids=None)
    assert finished.generated_log_probs == [-0.25]
    assert finished.generated_top_n_logprobs == [{"<12>": -0.25, "<13>": -1.0}]
    assert finished.tpot == [0.25]
    assert (finished.generated_tokens, finished.generated_text) == ([10, 11, 12], None)
    assert finished.finalize_text(engine.controller.tokenizer).generated_text == "<10,11,12>"

    params = SamplingParams(num_tokens_to_generate=-1, termination_id=-1)
    failed = DynamicInferenceRequest(
        request_id=42, prompt_tokens=torch.tensor([3, 4]), sampling_params=params
    )
    failed_record = DynamicInferenceRequestRecord.from_request(failed)
    failed_future = asyncio.get_running_loop().create_future()
    engine.requests = {42: types.SimpleNamespace(record=failed_record, future=failed_future)}
    engine.failed_request_ids = []
    engine.rank, engine.use_coordinator, engine.is_mp_coordinator = 1, True, True
    submit = dynamic_engine_coordinator.Headers.SUBMIT_REQUEST.value
    message = [
        dynamic_engine_coordinator.msgpack.packb(
            [submit, 42, params.serialize(), None], use_bin_type=True
        ),
        dynamic_engine_coordinator.msgpack.packb([3, 4], use_bin_type=True),
        dynamic_engine_coordinator.msgpack.packb(None, use_bin_type=True),
        dynamic_engine_coordinator.msgpack.packb(None, use_bin_type=True),
    ]
    engine.add_request = lambda *_, **__: engine._handle_failed_request(42)
    socket = engine.socket_for_receiving_requests = mock.Mock()
    socket.recv_multipart.side_effect = [message, dynamic_engine_coordinator.zmq.Again]
    engine.model_parallel_publisher_socket, engine._pending_signals = mock.Mock(), deque()
    engine.local_metadata_ledger_enabled = False
    engine._drain_handoff_completion_notifications = mock.Mock(return_value=[])

    with mock.patch.object(failed_record, "merge", wraps=failed_record.merge) as merge:
        assert engine.schedule_requests() == 1

    failed_result = failed_future.result()
    collect = engine._collect_failed_requests
    assert merge.call_count == 1
    assert (engine.requests, engine.failed_request_ids, collect()) == ({}, [], [])
    assert (failed_result.status, failed_result.generated_text) == (Status.FAILED, None)
    assert socket.send_multipart.call_count == 1


def test_recompute_suspend_resume_readds_prefix_cached_request_with_fresh_hashes():
    """RECOMPUTE preserves resident order and resets only partial-prefill scores."""
    requests = [_make_prefix_cached_request_for_checkpoint(request_id=i) for i in range(23, 27)]
    decoding, partial_prefill = requests[:2]
    decoding.finished_chunk_token_count = len(decoding.prompt_tokens)
    decoding.prompt_log_probs = kept_log_probs = [-0.1]
    decoding.prompt_top_n_logprobs = kept_top_n = [{"<1>": -0.1}]
    partial_prefill.generated_tokens = []
    partial_prefill.finished_chunk_token_count = 2
    partial_prefill.remaining_prompt_tokens = partial_prefill.prompt_tokens[2:]
    partial_prefill.prompt_log_probs = [-0.4]
    partial_prefill.prompt_top_n_logprobs = [{"<2>": -0.4}]
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine.context = types.SimpleNamespace(
        chunked_prefill_request_id=-1,
        kv_cache_management_mode=KVCacheManagementMode.RECOMPUTE,
        static_kv_memory_pointers=True,
        request_ids=torch.tensor([25, 26, 23, 24]),
        total_request_count=4,
        paused_request_count=2,
        deallocate_inference_state_buffers=mock.Mock(),
        reinitialize_inference_state_buffers=mock.Mock(),
    )
    to_record = DynamicInferenceRequestRecord.from_request
    engine.requests = {
        request.request_id: types.SimpleNamespace(record=to_record(request)) for request in requests
    }
    engine.waiting_request_ids = deque()
    engine.state = EngineState.RUNNING
    engine.controller = types.SimpleNamespace(
        _async_sched_forward=types.SimpleNamespace(clear=mock.Mock())
    )
    engine.unified_memory_level = 0
    engine.use_coordinator = False
    engine._vision_embedding_cache = {}
    engine._vision_embedding_cache_bytes = 0
    engine._add_request = mock.Mock()
    engine._notify_cond_for_new_request = mock.Mock(return_value=None)
    engine._loop = types.SimpleNamespace(call_soon_threadsafe=mock.Mock())

    with (
        mock.patch.object(DynamicInferenceEngine, "suspend_resume_ctx", return_value=nullcontext()),
        mock.patch.object(InferenceMode, "unset_active"),
        mock.patch.object(InferenceMode, "set_active"),
        mock.patch.object(torch.cuda, "synchronize"),
    ):
        engine.suspend()
        _assert_prefix_cache_checkpoint(decoding, engine.get_request(decoding.request_id))
        assert (decoding.prompt_log_probs, decoding.prompt_top_n_logprobs) == (
            kept_log_probs,
            kept_top_n,
        )
        assert partial_prefill.remaining_prompt_tokens is partial_prefill.prompt_tokens
        assert partial_prefill.finished_chunk_token_count == 0
        assert partial_prefill.prompt_log_probs is partial_prefill.prompt_top_n_logprobs is None

        engine.resume()

    assert engine.context.deallocate_inference_state_buffers.call_count == 1
    assert engine.context.reinitialize_inference_state_buffers.call_count == 1
    engine.controller._async_sched_forward.clear.assert_called_once_with()
    assert engine.state == EngineState.RUNNING
    replayed = [call.args[0].request_id for call in engine._add_request.call_args_list]
    assert replayed == [23, 24, 26, 25]


def test_resume_resalts_requests_admitted_before_the_weight_epoch_bump():
    """Requests holding no KV at resume must hash under the post-refit weights.

    Under PERSIST the prefix cache survives the refit. A request still waiting
    at suspend, or submitted while suspended (the coordinator loop keeps
    admitting), would otherwise match blocks the old weights computed. Requests
    with prefill or decode progress keep their original salt.
    """
    block_size = 4
    prompt = list(range(100, 100 + 4 * block_size))
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine.context = types.SimpleNamespace(
        block_size_tokens=block_size,
        enable_prefix_caching=True,
        chunked_prefill_request_id=-1,
        kv_cache_management_mode=KVCacheManagementMode.PERSIST,
        static_kv_memory_pointers=True,
        deallocate_inference_state_buffers=mock.Mock(),
        reinitialize_inference_state_buffers=mock.Mock(),
        add_vlm_request_data=mock.Mock(),
    )
    engine.controller = types.SimpleNamespace(
        inference_wrapped_model=types.SimpleNamespace(validate_input_modalities=mock.Mock())
    )
    engine.requests = {}
    engine.waiting_request_ids = deque()
    engine.state = EngineState.RUNNING
    engine.unified_memory_level = 0
    engine.use_coordinator = False
    engine.allow_stale_multimodal_embeddings = True
    engine.vision_embedding_cache_max_bytes = 0
    engine._vision_embedding_cache = OrderedDict()
    engine._vision_embedding_cache_bytes = 0
    engine._loop = types.SimpleNamespace(call_soon_threadsafe=mock.Mock())
    engine._notify_cond_for_new_request = mock.Mock(return_value=None)

    def register(request, *, is_resume=False):
        if not is_resume:
            engine.requests[request.request_id] = types.SimpleNamespace(
                record=DynamicInferenceRequestRecord.from_request(request)
            )
            engine.waiting_request_ids.append(request.request_id)

    engine._add_request = mock.Mock(side_effect=register)

    def hashes(salt):
        return compute_block_hashes_batched(
            torch.tensor(prompt, dtype=torch.int64), block_size, cache_salt=salt
        )

    with (
        mock.patch.object(torch.cuda, "current_device", return_value="cpu"),
        mock.patch.object(DynamicInferenceEngine, "suspend_resume_ctx", return_value=nullcontext()),
        mock.patch.object(InferenceMode, "unset_active"),
        mock.patch.object(InferenceMode, "set_active"),
        mock.patch.object(torch.cuda, "synchronize"),
    ):
        # Served under the pre-refit weights; its blocks stay published under PERSIST.
        engine.add_request(1, prompt)
        published = set(engine.get_request(1).precomputed_block_hashes)
        decoding = engine.get_request(1)
        decoding.finished_chunk_token_count = len(prompt)
        decoding.generated_tokens = [7]
        engine.waiting_request_ids.remove(1)

        # Part-way through a chunked prefill under the old weights.
        engine.add_request(2, prompt)
        partial = engine.get_request(2)
        partial.finished_chunk_token_count = block_size
        partial.remaining_prompt_tokens = partial.prompt_tokens[block_size:]

        # Still waiting when the refit begins.
        engine.add_request(3, prompt)
        engine._add_request(
            DynamicVLMInferenceRequest(
                request_id=5,
                prompt_tokens=torch.tensor(prompt, dtype=torch.int64),
                sampling_params=SamplingParams(),
                block_size_tokens=block_size,
                enable_prefix_caching=True,
                block_hash_salt=dynamic_engine_requests._weight_scoped_salt(0, {0: "img-a"}),
                media_block_hash_index={0: "img-a"},
                media_hash_keychain=("img-a",),
                num_img_embeddings_per_tile=0,
                imgs=None,
                num_tiles=None,
                decoder_seq_length=0,
                image_embeddings=torch.zeros(1),
                image_token_mask=torch.zeros(1),
            )
        )

        engine.suspend()
        # Submitted while suspended for the refit.
        engine.add_request(4, prompt)
        assert set(engine.get_request(4).precomputed_block_hashes) <= published

        engine.resume()
        engine.add_request(6, prompt)

    new_salt = dynamic_engine_requests._weight_scoped_salt(1, None)
    for request_id in (3, 4):
        request = engine.get_request(request_id)
        assert request.block_hash_salt == new_salt
        assert request.precomputed_block_hashes == hashes(new_salt)
        assert published.isdisjoint(request.precomputed_block_hashes)
        assert request.num_matched_prefix_blocks == 0
    # A post-resume arrival hashes identically, so the two can still share KV.
    assert engine.get_request(6).precomputed_block_hashes == hashes(new_salt)

    vlm_salt = dynamic_engine_requests._weight_scoped_salt(1, {0: "img-a"})
    assert engine.get_request(5).block_hash_salt == vlm_salt
    assert engine.get_request(5).precomputed_block_hashes == hashes(vlm_salt)

    # Requests with progress keep the generation their leading blocks were computed by.
    for request_id in (1, 2):
        request = engine.get_request(request_id)
        assert request.block_hash_salt is None
        assert request.precomputed_block_hashes == hashes(None)


def test_first_resume_reencodes_media_queued_before_the_weights():
    """Media queued on a start_suspended engine is encoded before the weights are in place.

    The first resume() must re-encode it and restore the context entry the deferred capture
    cleared, even when stale embeddings are allowed; later cycles honor that flag again.
    """
    stale, fresh = torch.zeros(2, 1, 4), torch.ones(2, 1, 4)
    request = DynamicVLMInferenceRequest(
        request_id=7,
        prompt_tokens=torch.tensor([10, 99, 99, 20]),
        sampling_params=SamplingParams(num_tokens_to_generate=2, termination_id=0),
        media_block_hash_index={1: "media"},
        media_hash_keychain=("media",),
        num_img_embeddings_per_tile=2,
        imgs=torch.ones(1, 3, 4, 4),
        num_tiles=torch.tensor([1]),
        decoder_seq_length=0,
        image_embeddings=stale,
        image_token_mask=torch.tensor([-1, 0, 1, -1]),
    )
    context_media = {7: stale}
    encoder = mock.Mock(return_value=fresh)
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine.context = types.SimpleNamespace(
        chunked_prefill_request_id=-1,
        kv_cache_management_mode=KVCacheManagementMode.PERSIST,
        static_kv_memory_pointers=True,
        deallocate_inference_state_buffers=mock.Mock(),
        reinitialize_inference_state_buffers=mock.Mock(),
        add_vlm_request_data=lambda request_id, image_embeddings, image_token_mask: (
            context_media.__setitem__(request_id, image_embeddings)
        ),
    )
    engine.controller = types.SimpleNamespace(
        inference_wrapped_model=types.SimpleNamespace(_forward_vision_encoder=encoder)
    )
    engine.requests = {
        7: types.SimpleNamespace(record=DynamicInferenceRequestRecord.from_request(request))
    }
    engine.waiting_request_ids = deque([7])
    engine.resume_request_ids = []
    engine.state = EngineState.SUSPENDED
    engine._deferred_cuda_graph_capture = True
    # Capturing resets the context, which drops its media entries.
    engine.create_cuda_graphs = mock.Mock(side_effect=context_media.clear)
    engine.unified_memory_level = 0
    engine.use_coordinator = False
    engine.allow_stale_multimodal_embeddings = True
    engine.vision_embedding_cache_max_bytes = 1 << 20
    engine._vision_embedding_cache = OrderedDict({("media",): _make_vision_cache_entry(stale)})
    engine._vision_embedding_cache_bytes = 0
    engine._add_request = mock.Mock()
    engine._notify_cond_for_new_request = mock.Mock(return_value=None)
    engine._loop = types.SimpleNamespace(call_soon_threadsafe=mock.Mock())

    with (
        mock.patch.object(DynamicInferenceEngine, "suspend_resume_ctx", return_value=nullcontext()),
        mock.patch.object(InferenceMode, "unset_active"),
        mock.patch.object(InferenceMode, "set_active"),
        mock.patch.object(torch.cuda, "synchronize"),
    ):
        engine.resume()
        assert request.image_embeddings is fresh
        assert context_media[7] is fresh
        assert engine._vision_embedding_cache[("media",)].embedding is fresh

        engine.suspend()
        engine.resume()

    encoder.assert_called_once()
    assert request.image_embeddings is fresh


def test_gc_mode_defers_full_collections_until_idle_or_shutdown():
    """`defer_full` stops automatic full collections while the engine serves; a due one runs
    when the engine idles, and a stopped engine restores them even if it was never suspended."""
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine._staging_tasks = set()
    engine.requests = {}
    engine.zmq_context = types.SimpleNamespace(closed=True)
    engine._state_events = {EngineState.STOPPED: asyncio.Event()}
    engine.gc_mode = "defer_full"
    thresholds = gc.get_threshold()
    try:
        engine._enter_custom_gc_mode()
        assert gc.get_threshold() == (*thresholds[:2], DeferredFullGC.DEFERRED_THRESHOLD)

        with mock.patch.object(gc, "collect", return_value=0) as collect:
            # One is due once more middle collections have run than the replaced threshold.
            with mock.patch.object(gc, "get_count", return_value=(0, 0, thresholds[2])):
                engine._collect_gc_while_idle()
            collect.assert_not_called()
            with mock.patch.object(gc, "get_count", return_value=(0, 0, thresholds[2] + 1)):
                engine._collect_gc_while_idle()
            collect.assert_called_once_with()

            asyncio.run(engine.shutdown())
            assert engine.state == EngineState.STOPPED
            assert gc.get_threshold() == thresholds
            assert collect.call_count == 2
            # The mode is exited once: a later exit, as shutdown after a suspend, does nothing.
            engine._exit_custom_gc_mode()
            assert collect.call_count == 2
    finally:
        DeferredFullGC.unset_active()


def test_add_request_defaults_sampling_params():
    """The public optional sampling argument constructs a fresh default before token handling."""
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine.requests = {}
    engine.context = types.SimpleNamespace(block_size_tokens=4, enable_prefix_caching=False)
    engine.controller = types.SimpleNamespace(
        inference_wrapped_model=types.SimpleNamespace(validate_input_modalities=mock.Mock())
    )
    expected_future = object()
    engine._add_request = mock.Mock(return_value=expected_future)
    tokens = torch.tensor([1, 2], dtype=torch.int64)

    with mock.patch(
        "megatron.core.inference.engines.dynamic.engine.torch.tensor", return_value=tokens
    ):
        result = engine.add_request(3, [1, 2])
        engine.add_request(4, [1, 2])

    first_request = engine._add_request.call_args_list[0].args[0]
    second_request = engine._add_request.call_args_list[1].args[0]
    assert result is expected_future
    assert isinstance(first_request.sampling_params, SamplingParams)
    assert first_request.sampling_params is not second_request.sampling_params
    assert first_request.sampling_params.add_BOS is False


def test_add_request_rejects_duplicate_id_before_mutation():
    """An external duplicate fails before tokenization or request-state mutation."""
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine.requests = {7: object()}
    engine.controller = types.SimpleNamespace(tokenize_prompt=mock.Mock())
    engine._add_request = mock.Mock()

    with pytest.raises(ValueError, match="Request ID 7 is already active"):
        engine.add_request(7, "duplicate")

    engine.controller.tokenize_prompt.assert_not_called()
    engine._add_request.assert_not_called()

    duplicate = DynamicInferenceRequest(
        request_id=7,
        prompt_tokens=torch.tensor([1, 2]),
        sampling_params=SamplingParams(num_tokens_to_generate=1),
    )
    with pytest.raises(ValueError, match="Request ID 7 is already active"):
        DynamicInferenceEngine._add_request(engine, duplicate)
    assert duplicate.status is None


def test_drained_reset_preserves_coordinator_runtime_state():
    """A drained reset clears batch data without rebinding coordinator-loop state."""
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine.context = types.SimpleNamespace(reset=mock.Mock())
    engine.controller = types.SimpleNamespace(
        _async_sched_forward=types.SimpleNamespace(clear=mock.Mock())
    )
    engine.num_speculative_tokens = 0
    engine.requests = {}
    engine.use_coordinator = True
    engine._loop = object()
    engine._cond = asyncio.Condition()
    engine._state_events = {state: asyncio.Event() for state in engine._STATE_EVENTS}
    engine.state = EngineState.PAUSED
    engine._state_events[EngineState.PAUSED].set()
    engine._pending_signals = deque([b"pending-control"])
    engine.resume_request_ids = []
    engine._vision_embedding_cache = {"cached": _make_vision_cache_entry(torch.ones(1))}
    engine._vision_embedding_cache_bytes = 4
    # Drained, so the staging backlog peak is a stale per-run statistic.
    engine._staging_tasks = set()
    engine._staging_tasks_peak = 3

    loop = engine._loop
    condition = engine._cond
    state_events = engine._state_events
    pending_signals = engine._pending_signals
    with (
        mock.patch(
            "megatron.core.inference.engines.dynamic.engine.torch.distributed.get_rank",
            return_value=0,
        ),
        mock.patch(
            "megatron.core.inference.engines.dynamic.engine.torch.cuda.Event",
            return_value=mock.Mock(),
        ),
    ):
        engine.reset()

    assert engine.use_coordinator is True
    assert engine._loop is loop
    assert engine._cond is condition
    assert engine._state_events is state_events
    assert engine.state == EngineState.PAUSED
    assert engine._state_events[EngineState.PAUSED].is_set()
    assert engine._pending_signals is pending_signals
    assert list(engine._pending_signals) == [b"pending-control"]
    assert engine.resume_request_ids is None
    assert not engine._vision_embedding_cache
    assert engine._vision_embedding_cache_bytes == 0
    assert engine._staging_tasks_peak == 0
    engine.context.reset.assert_called_once_with()
    engine.controller._async_sched_forward.clear.assert_called_once_with()


def test_drained_reset_rejects_suspended_state_before_context_mutation():
    """Reset rejects states whose inference storage may be deallocated."""
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine._state_events = {}
    engine.state = EngineState.SUSPENDED
    engine.context = types.SimpleNamespace(reset=mock.Mock())
    engine.controller = types.SimpleNamespace(
        _async_sched_forward=types.SimpleNamespace(clear=mock.Mock())
    )

    with pytest.raises(RuntimeError, match="only be reset while RUNNING or PAUSED"):
        engine.reset()

    engine.context.reset.assert_not_called()
    engine.controller._async_sched_forward.clear.assert_not_called()


@pytest.mark.parametrize(
    ("requests", "staging_tasks", "match"),
    [
        ({7: object()}, set(), "must drain all requests before reset"),
        # A staged reply outlives its request, so an empty request table is not enough.
        ({}, {object()}, "must drain all payload staging before reset"),
    ],
    ids=["outstanding-requests", "in-flight-staging"],
)
def test_drained_reset_rejects_undrained_work_before_mutation(requests, staging_tasks, match):
    """Reset rejects outstanding requests or payload staging before clearing engine state."""
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine._state_events = {}
    engine.state = EngineState.RUNNING
    engine.requests = requests
    engine._staging_tasks = staging_tasks
    engine.context = types.SimpleNamespace(reset=mock.Mock())
    engine.controller = types.SimpleNamespace(
        _async_sched_forward=types.SimpleNamespace(clear=mock.Mock())
    )

    with pytest.raises(RuntimeError, match=match):
        engine.reset()

    assert engine.requests is requests
    assert engine._staging_tasks is staging_tasks
    engine.context.reset.assert_not_called()
    engine.controller._async_sched_forward.clear.assert_not_called()


def _make_request_entry(loop, request_id: int, status: Status, resolve: bool = True):
    request = DynamicInferenceRequest(
        request_id=request_id,
        prompt_tokens=torch.tensor([1, 2]),
        sampling_params=SamplingParams(num_tokens_to_generate=1),
        status=status,
    )
    entry = types.SimpleNamespace(
        record=DynamicInferenceRequestRecord.from_request(request), future=loop.create_future()
    )
    if resolve:
        entry.future.set_result(entry.record.merge())
    return entry


def test_generate_collects_own_invalid_batch_without_model_step():
    """A synchronous all-invalid call returns its failures without taking unrelated ones."""
    loop = asyncio.new_event_loop()
    try:
        engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
        engine.request_counter = iter(range(10))
        engine.requests = {}
        engine.failed_request_ids = []
        engine.step_modern = mock.Mock()

        engine.requests[9] = _make_request_entry(loop, 9, Status.FAILED)
        engine.failed_request_ids.append(9)

        def reject_request(request_id, _prompt, _sampling_params):
            entry = _make_request_entry(loop, request_id, Status.FAILED)
            engine.requests[request_id] = entry
            engine.failed_request_ids.append(request_id)
            return entry.future

        engine.add_request = mock.Mock(side_effect=reject_request)

        results = engine.generate(["bad-a", "bad-b"], SamplingParams())

        assert [request.request_id for request in results] == [0, 1]
        assert all(request.status == Status.FAILED for request in results)
        engine.step_modern.assert_not_called()
        assert engine.failed_request_ids == [9]
        assert set(engine.requests) == {9}
    finally:
        loop.close()


def test_generate_mixed_batch_waits_only_for_its_pending_future():
    """Mixed admission returns failed and completed requests without an extra empty step."""
    loop = asyncio.new_event_loop()
    try:
        engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
        engine.request_counter = iter(range(10))
        engine.requests = {}
        engine.failed_request_ids = []
        engine.context = mock.Mock()
        engine.finished_request_count = 0

        def add_request(request_id, _prompt, _sampling_params):
            status = Status.FAILED if request_id == 0 else Status.ACTIVE_AND_GENERATING_TOKENS
            entry = _make_request_entry(loop, request_id, status, resolve=request_id == 0)
            engine.requests[request_id] = entry
            if request_id == 0:
                engine.failed_request_ids.append(request_id)
            return entry.future

        def finish_pending_request():
            entry = engine.requests.pop(1)
            entry.record[-1].status = Status.COMPLETED
            finished_request = engine._complete_request(entry)
            return {"finished_requests": [finished_request]}

        engine.add_request = mock.Mock(side_effect=add_request)
        engine.step_modern = mock.Mock(side_effect=finish_pending_request)

        results = engine.generate(["bad", "good"], SamplingParams())

        assert [request.request_id for request in results] == [0, 1]
        assert [request.status for request in results] == [Status.FAILED, Status.COMPLETED]
        engine.step_modern.assert_called_once_with()
        assert engine.failed_request_ids == []
        assert engine.requests == {}
    finally:
        loop.close()


@pytest.mark.parametrize("replay", [True, False], ids=["routing-replayed", "routing-off"])
def test_snapshot_live_requests(replay):
    """Every entry but a failed one is copied, with the finish reason the engine records when it
    detects a stop, one pass before completion, kept across the segment an eviction opens, and,
    under routing replay, the routing its blocks still hold. Any loop may run the snapshot while
    none runs the engine, as between a suspend and a resume driven inline; a live engine loop
    refuses the others."""
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine._loop, other_loop = asyncio.new_event_loop(), asyncio.new_event_loop()
    active = Status.ACTIVE_AND_GENERATING_TOKENS
    live, stop_hit, stop_masked, failed, waiting, requeued, stop_evicted = (
        _make_request_entry(engine._loop, request_id, status, resolve=False)
        for request_id, status in (
            (1, active),
            (2, active),
            (3, active),
            (4, Status.FAILED),
            (5, active),
            (6, active),
            (7, active),
        )
    )
    engine.requests = {
        1: live,
        2: stop_hit,
        3: stop_masked,
        4: failed,
        5: waiting,
        6: requeued,
        7: stop_evicted,
    }
    # The engine records a stop's reason when it detects it, a step before completion.
    stop_hit.record[-1].finish_reason = stop_masked.record[-1].finish_reason = "stop"
    stop_evicted.record[-1].finish_reason = "stop"
    # Routing replay keeps each token's expert choices in the blocks a request owns and reads them
    # back at completion; a snapshot reads every generating request's the same way, its last
    # token's apart.
    live.record[-1].generated_tokens, stop_hit.record[-1].generated_tokens = [9], [5, 6]
    stop_masked.record[-1].generated_tokens = [8]  # the waiting entry has generated nothing yet
    # Evicted and re-queued: tokens banked, but no context row — its routing is recomputed.
    requeued.record[-1].generated_tokens = [7]
    # Stop detected, then evicted: the segment the eviction opens keeps the reason.
    stop_evicted.record[-1].generated_tokens = [5]
    stop_evicted.record.checkpoint()
    live.record[-1].sampling_params.num_tokens_to_generate = 4
    stop_hit.record[-1].sampling_params.num_tokens_to_generate = 2
    requeued.record[-1].sampling_params.num_tokens_to_generate = 3
    routing = {
        20: np.full((3, 1, 2), 2),
        30: np.full((2, 1, 2), 3),
        40: np.full((2, 1, 2), 1),
        50: np.full((1, 1, 2), 5),
    }
    reads = []

    def reconstruct(block_ids, total_routing_tokens):
        reads.append((block_ids, total_routing_tokens))
        return routing[block_ids[0]]

    engine.context = types.SimpleNamespace(
        request_ids=object(),  # resident: the bookkeeping tensors exist (not suspended)
        kv_block_allocator=types.SimpleNamespace(
            routing_replay=types.SimpleNamespace(
                has_data=mock.Mock(return_value=replay), reconstruct_routing_from_blocks=reconstruct
            )
        ),
        get_index_of_request={1: 2, 2: 0, 3: 1, 5: 3, 6: -1}.__getitem__,
        get_committed_kv_block_ids=[[20, 21], [30], [40], [50]].__getitem__,
    )
    expected = [
        LiveRequestSnapshot.from_record(entry.record)
        for entry in (live, stop_hit, stop_masked, waiting, requeued, stop_evicted)
    ]
    assert [s.record.finish_reason for s in expected] == [None, "stop", "stop", None, None, "stop"]
    routed = [routing[40], routing[20], routing[30], None, None, None] if replay else [None] * 6

    def listed(arrays):
        return [None if array is None else array.tolist() for array in arrays]

    def check(snapshots):
        # Dataclass equality cannot look through an array, so the routing is checked apart.
        assert listed(s.payload.routing_indices for s in snapshots) == listed(routed)
        resumes = [ResumedGeneration.from_snapshot(s) for s in snapshots]
        assert listed(resume.routing_indices for resume in resumes) == listed(routed)
        plain = [replace(s, payload=replace(s.payload, routing_indices=None)) for s in snapshots]
        assert plain == expected

    check(engine._loop.run_until_complete(engine.snapshot_live_requests()))
    assert reads == ([([40], 2), ([20, 21], 3), ([30], 2)] if replay else [])
    check(other_loop.run_until_complete(engine.snapshot_live_requests()))

    thread = threading.Thread(target=engine._loop.run_forever, daemon=True)
    thread.start()
    try:
        for _ in range(1000):
            if engine._loop.is_running():
                break
            time.sleep(0.001)
        with pytest.raises(RuntimeError, match="engine loop"):
            other_loop.run_until_complete(engine.snapshot_live_requests())
        on_loop = asyncio.run_coroutine_threadsafe(engine.snapshot_live_requests(), engine._loop)
        check(on_loop.result(timeout=5))
    finally:
        engine._loop.call_soon_threadsafe(engine._loop.stop)
        thread.join(timeout=5)
        engine._loop.close()
        other_loop.close()


def test_vision_state_invalidation_marks_request_local_embeddings_stale():
    request = DynamicVLMInferenceRequest(
        request_id=31,
        prompt_tokens=torch.tensor([99, 99, 5]),
        sampling_params=SamplingParams(num_tokens_to_generate=1, termination_id=-1),
        num_img_embeddings_per_tile=0,
        imgs=torch.ones(1),
        num_tiles=torch.tensor([1]),
        imgs_sizes=torch.tensor([[1, 1]]),
        decoder_seq_length=0,
        image_embeddings=torch.ones(2, 1, 4),
        image_token_mask=torch.tensor([0, 1, -1]),
    )
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine.allow_stale_multimodal_embeddings = False
    engine._vision_embedding_cache = {
        "media": dynamic_engine_multimodal._VisionCacheEntry(
            embedding=request.image_embeddings,
            modality="image",
            imgs=request.imgs,
            num_tiles=request.num_tiles,
            num_img_embeddings_per_tile=request.num_img_embeddings_per_tile,
            imgs_sizes=request.imgs_sizes,
            num_frames=request.num_frames,
        )
    }
    engine._vision_embedding_cache_bytes = request.image_embeddings.numel() * 4
    engine.requests = {
        request.request_id: types.SimpleNamespace(
            record=DynamicInferenceRequestRecord.from_request(request)
        )
    }

    engine._invalidate_vision_state()

    assert not engine._vision_embedding_cache
    assert engine._vision_embedding_cache_bytes == 0
    assert request.image_embeddings is None
    assert request.image_token_mask.tolist() == [0, 1, -1]


def test_finished_vlm_reply_omits_input_only_tensors():
    request = DynamicVLMInferenceRequest(
        request_id=31,
        prompt_tokens=torch.tensor([99, 5]),
        sampling_params=SamplingParams(num_tokens_to_generate=1, termination_id=-1),
        num_img_embeddings_per_tile=0,
        imgs=torch.ones(1),
        num_tiles=torch.tensor([1]),
        imgs_sizes=torch.tensor([[1, 1]]),
        num_frames=torch.tensor([1]),
        video_frame_indices=[[0]],
        video_fps=[30.0],
        decoder_seq_length=0,
        image_embeddings=torch.ones(1, 1, 4),
        image_token_mask=torch.tensor([0, -1]),
    )
    request.generated_tokens = [7]
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine.payload_stager = None

    engine.local_metadata_ledger_enabled = False
    serialized = engine._serialize_finished_request(request, None)

    assert serialized["generated_tokens"] == [7]
    for key in (
        "imgs",
        "num_tiles",
        "imgs_sizes",
        "num_frames",
        "video_frame_indices",
        "video_fps",
        "image_embeddings",
        "image_token_mask",
    ):
        assert key in serialized
        assert serialized[key] is None


def test_vision_state_invalidation_can_explicitly_retain_stale_embeddings():
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine.allow_stale_multimodal_embeddings = True
    engine._vision_embedding_cache = {"media": _make_vision_cache_entry(torch.ones(1))}
    engine._vision_embedding_cache_bytes = 4
    engine.requests = {}

    engine._invalidate_vision_state()

    assert "media" in engine._vision_embedding_cache
    assert engine._vision_embedding_cache_bytes == 4


def test_refresh_vlm_request_recomputes_embeddings_from_preserved_mask():
    request = DynamicVLMInferenceRequest(
        request_id=32,
        prompt_tokens=torch.tensor([99, 99, 5, 7]),
        sampling_params=SamplingParams(num_tokens_to_generate=1, termination_id=-1),
        block_hash_salt={0: "w7\0media"},
        media_block_hash_index={0: "media"},
        media_hash_keychain=("media",),
        num_img_embeddings_per_tile=0,
        imgs=torch.ones(1),
        num_tiles=None,
        imgs_sizes=torch.tensor([[1, 1]]),
        num_frames=torch.tensor([1]),
        video_frame_indices=[[0]],
        video_fps=[30.0],
        decoder_seq_length=0,
        image_embeddings=None,
        image_token_mask=torch.tensor([0, 1, -1]),
    )
    wrapper = types.SimpleNamespace(
        _forward_vision_encoder=mock.Mock(return_value=torch.ones(2, 1, 4))
    )
    retained_imgs = mock.Mock()
    device_imgs = torch.ones(1)
    retained_imgs.to.return_value = device_imgs
    request.imgs = retained_imgs
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine.controller = types.SimpleNamespace(inference_wrapped_model=wrapper, tokenizer=object())
    engine.context = types.SimpleNamespace(add_vlm_request_data=mock.Mock())
    engine._cache_vision_embedding = mock.Mock()

    engine._refresh_vlm_request_data(request)

    retained_imgs.to.assert_called_once_with(device=request.prompt_tokens.device)
    encoder_args, encoder_kwargs = wrapper._forward_vision_encoder.call_args
    assert encoder_args[0] is device_imgs
    assert encoder_kwargs["num_image_tiles"] is None
    assert encoder_kwargs["imgs_sizes"].device == request.prompt_tokens.device
    assert encoder_kwargs["num_frames"].device == request.prompt_tokens.device
    assert request.image_embeddings is wrapper._forward_vision_encoder.return_value
    assert request.image_token_mask.tolist() == [0, 1, -1, -1]
    engine._cache_vision_embedding.assert_called_once()
    assert engine._cache_vision_embedding.call_args.args[0] == ("media",)
    engine.context.add_vlm_request_data.assert_called_once_with(
        request.request_id,
        image_embeddings=request.image_embeddings,
        image_token_mask=request.image_token_mask,
    )


def test_refresh_vlm_request_without_mask_fails_for_compact_admitted_request():
    request = DynamicVLMInferenceRequest(
        request_id=34,
        prompt_tokens=torch.tensor([99, 99, 5]),
        sampling_params=SamplingParams(num_tokens_to_generate=1, termination_id=-1),
        num_img_embeddings_per_tile=0,
        imgs=torch.ones(1),
        num_tiles=None,
        imgs_sizes=torch.tensor([[1, 1]]),
        decoder_seq_length=0,
        image_embeddings=None,
        image_token_mask=None,
    )
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine.controller = types.SimpleNamespace(
        inference_wrapped_model=types.SimpleNamespace(), tokenizer=object()
    )

    with pytest.raises(RuntimeError, match="media token mask was not retained"):
        engine._refresh_vlm_request_data(request)


def test_refresh_stitched_request_preserves_generated_media_token_as_text():
    original_mask = torch.tensor([0, 1, -1])
    request = DynamicVLMInferenceRequest(
        request_id=33,
        # The last 99 was generated and must remain text rather than becoming
        # a third media embedding position during a weight-refit refresh.
        prompt_tokens=torch.tensor([99, 99, 5, 99]),
        sampling_params=SamplingParams(num_tokens_to_generate=1, termination_id=-1),
        media_tokens_preexpanded=True,
        num_img_embeddings_per_tile=0,
        imgs=torch.ones(1),
        num_tiles=None,
        imgs_sizes=torch.tensor([[1, 1]]),
        decoder_seq_length=0,
        image_embeddings=None,
        image_token_mask=original_mask,
    )
    wrapper = types.SimpleNamespace(
        build_preexpanded_media_token_mask=mock.Mock(
            side_effect=AssertionError("the preserved stitched mask must be reused")
        ),
        _forward_vision_encoder=mock.Mock(return_value=torch.ones(2, 1, 4)),
    )
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine.controller = types.SimpleNamespace(inference_wrapped_model=wrapper)
    engine.context = types.SimpleNamespace(add_vlm_request_data=mock.Mock())
    engine._cache_vision_embedding = mock.Mock()

    engine._refresh_vlm_request_data(request)

    assert request.image_token_mask.tolist() == [0, 1, -1, -1]
    wrapper.build_preexpanded_media_token_mask.assert_not_called()
    engine.context.add_vlm_request_data.assert_called_once_with(
        request.request_id,
        image_embeddings=request.image_embeddings,
        image_token_mask=request.image_token_mask,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_checkpointed_vlm_request_refreshes_cpu_media_on_gpu():
    device = torch.device("cuda", torch.cuda.current_device())
    imgs = torch.ones(1)
    imgs_sizes = torch.tensor([[1, 1]])
    original_request = DynamicVLMInferenceRequest(
        request_id=33,
        prompt_tokens=torch.tensor([99, 99, 5], device=device),
        sampling_params=SamplingParams(num_tokens_to_generate=4, termination_id=-1),
        block_hash_salt={0: "media"},
        media_block_hash_index={0: "media"},
        media_hash_keychain=("media",),
        num_img_embeddings_per_tile=0,
        imgs=imgs,
        num_tiles=torch.tensor([1]),
        imgs_sizes=imgs_sizes,
        decoder_seq_length=0,
        generated_tokens=[7, 8],
        image_embeddings=torch.full((2, 1, 4), -1.0),
        image_token_mask=torch.tensor([0, 1, -1]),
    )
    record = DynamicInferenceRequestRecord.from_request(original_request)
    record.checkpoint()
    checkpointed_request = record[-1]

    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine.allow_stale_multimodal_embeddings = False
    engine._vision_embedding_cache = {
        "media": _make_vision_cache_entry(
            original_request.image_embeddings,
            imgs=original_request.imgs,
            imgs_sizes=original_request.imgs_sizes,
            num_tiles=original_request.num_tiles,
        )
    }
    engine._vision_embedding_cache_bytes = original_request.image_embeddings.numel() * 4
    engine.requests = {checkpointed_request.request_id: types.SimpleNamespace(record=record)}
    refreshed_embeddings = torch.ones(2, 1, 4, device=device)
    wrapper = types.SimpleNamespace(
        _forward_vision_encoder=mock.Mock(return_value=refreshed_embeddings)
    )
    engine.controller = types.SimpleNamespace(inference_wrapped_model=wrapper, tokenizer=object())
    engine.context = types.SimpleNamespace(add_vlm_request_data=mock.Mock())
    engine._cache_vision_embedding = mock.Mock()

    engine._invalidate_vision_state()
    engine._refresh_vlm_request_data(checkpointed_request)

    assert checkpointed_request.prompt_tokens.tolist() == [99, 99, 5, 7, 8]
    assert checkpointed_request.prompt_tokens.device == device
    assert checkpointed_request.imgs is imgs
    assert checkpointed_request.imgs_sizes is imgs_sizes
    assert checkpointed_request.media_block_hash_index == {0: "media"}
    assert checkpointed_request.imgs.device.type == "cpu"
    assert checkpointed_request.imgs_sizes.device.type == "cpu"
    assert checkpointed_request.image_embeddings is refreshed_embeddings
    assert checkpointed_request.image_token_mask.tolist() == [0, 1, -1, -1, -1]
    encoder_args, encoder_kwargs = wrapper._forward_vision_encoder.call_args
    assert encoder_args[0].device == checkpointed_request.prompt_tokens.device
    assert encoder_kwargs["num_image_tiles"].device == checkpointed_request.prompt_tokens.device
    assert encoder_kwargs["imgs_sizes"].device == checkpointed_request.prompt_tokens.device
    engine.context.add_vlm_request_data.assert_called_once_with(
        checkpointed_request.request_id,
        image_embeddings=refreshed_embeddings,
        image_token_mask=checkpointed_request.image_token_mask,
    )


@pytest.mark.parametrize("scored_before", [0, 2])
def test_cached_prompt_log_probs_wait_for_preceding_scores(scored_before):
    """Cached rows for a later chunk are placed only after the scores before them."""
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine.controller = types.SimpleNamespace(
        tokenizer=types.SimpleNamespace(detokenize=lambda token_ids: f"tok_{token_ids[0]}")
    )
    start = scored_before + 2
    request = types.SimpleNamespace(
        prompt_log_probs=[-float(i) for i in range(scored_before)] or None,
        prompt_top_n_logprobs=[{f"tok_{i}": -float(i)} for i in range(scored_before)] or None,
        sampling_params=types.SimpleNamespace(top_n_logprobs=1),
        cached_prompt_log_probs=[
            (
                start,
                torch.tensor([-start, -start - 1.0]).numpy(),
                torch.tensor([[-start], [-start - 1.0]]).numpy(),
                torch.tensor([[start], [start + 1]]).numpy(),
            )
        ],
    )

    # The two computed rows before the cached run have not arrived yet.
    engine._place_cached_prompt_log_probs(request)
    assert len(request.prompt_log_probs or []) == scored_before

    request.prompt_log_probs = (request.prompt_log_probs or []) + [
        -float(scored_before),
        -float(scored_before + 1),
    ]
    request.prompt_top_n_logprobs = (request.prompt_top_n_logprobs or []) + [{}, {}]
    engine._place_cached_prompt_log_probs(request)
    assert request.prompt_log_probs == [-float(i) for i in range(start + 2)]
    assert request.prompt_top_n_logprobs[start:] == [
        {f"tok_{start}": -float(start)},
        {f"tok_{start + 1}": -float(start + 1)},
    ]
    assert not request.cached_prompt_log_probs


def test_recomputed_prompt_scores_repair_the_original_segment():
    """Scores lost to a checkpoint are restored from the first complete recomputation."""
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    original = DynamicInferenceRequest(
        request_id=3,
        prompt_tokens=torch.arange(9),
        sampling_params=SamplingParams(
            num_tokens_to_generate=4,
            return_log_probs=True,
            skip_prompt_log_probs=False,
            top_n_logprobs=3,
        ),
    )
    # The request was checkpointed after one generated token, before its scores arrived.
    original.generated_tokens = [9]
    record = DynamicInferenceRequestRecord.from_request(original)
    record.checkpoint()
    recomputed = record[-1]
    entry = RequestEntry(record=record, future=mock.Mock())

    # A partial recomputation leaves the original segment untouched.
    recomputed.prompt_log_probs = [-float(i) for i in range(4)]
    recomputed.prompt_top_n_logprobs = [{"t": -float(i)} for i in range(4)]
    engine._promote_recomputed_prompt_scores(entry)
    assert original.prompt_log_probs is None

    # The recomputed prompt includes the generated token, so it has one extra row.
    recomputed.prompt_log_probs = [-float(i) for i in range(9)]
    recomputed.prompt_top_n_logprobs = [{"t": -float(i)} for i in range(9)]
    engine._promote_recomputed_prompt_scores(entry)
    assert original.prompt_log_probs == recomputed.prompt_log_probs[:8]
    assert original.prompt_top_n_logprobs == recomputed.prompt_top_n_logprobs[:8]
    assert original.prompt_log_probs is not recomputed.prompt_log_probs


def test_streaming_partials_are_sent():
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine._partial_emit_lengths = {}
    request = types.SimpleNamespace(
        generated_tokens=[11, 12, 13],
        generated_log_probs=[-0.1, -0.2, -0.3],
        generated_top_n_logprobs=[{"eleven": -0.01}, {"twelve": -0.02}, {"thirteen": -0.03}],
        prompt_log_probs=[-0.4],
        prompt_top_n_logprobs=[{"prompt": -0.04}],
        sampling_params=types.SimpleNamespace(
            streaming=True, return_log_probs=True, skip_prompt_log_probs=False
        ),
    )
    engine.requests = {7: types.SimpleNamespace(record=[request])}
    engine.socket_for_receiving_requests = mock.Mock()

    engine._try_send_streaming_partials()

    # Partials go out as [metadata, body] frames: the metadata names the request
    # ids so the coordinator can route without decoding the bodies.
    engine.socket_for_receiving_requests.send_multipart.assert_called_once()
    frames = engine.socket_for_receiving_requests.send_multipart.call_args.args[0]
    assert msgpack.unpackb(frames[0], raw=False) == [Headers.ENGINE_REPLY_PARTIAL.value, [7]]
    assert msgpack.unpackb(frames[1], raw=False)["new_tokens"] == [11, 12, 13]
    assert engine._partial_emit_lengths == {7: 3}
    partial = msgpack.unpackb(frames[1], raw=False)
    assert partial["new_top_n_logprobs"] == request.generated_top_n_logprobs
    assert partial["prompt_log_probs"] == request.prompt_log_probs
    assert partial["prompt_top_n_logprobs"] == request.prompt_top_n_logprobs


class _RecordingStager:
    """RequestPayloadStager test double: keeps every staged (uid, payload) and each stage by
    uid, and returns ``response_metadata``, or raises ``error`` without staging anything."""

    def __init__(self, error=None, response_metadata=None):
        self.staged = []
        self.error = error
        self.response_metadata = response_metadata or {}
        self.by_uid = {}

    def stage(self, uid, payload, *, finished_metadata, offload_params=None):
        if self.error is not None:
            raise self.error
        self.staged.append((uid, payload))
        self.by_uid[uid] = (payload, finished_metadata, offload_params)
        self.finished_metadata = finished_metadata
        self.offload_params = offload_params
        return RequestPayloadStageResult(response_metadata=self.response_metadata)


def _reply_request(uid, status, log_probs, *, streaming=False, return_prompt_tokens=False):
    request = DynamicInferenceRequest(
        request_id=1,
        uid=uid,
        prompt_tokens=torch.tensor([1, 2, 3]),
        sampling_params=SamplingParams(
            num_tokens_to_generate=2,
            termination_id=0,
            return_log_probs=True,
            streaming=streaming,
            return_prompt_tokens=return_prompt_tokens,
        ),
        generated_tokens=[10, 11],
    )
    request.status = status
    request.generated_log_probs = log_probs
    return request


def _sent_replies(engine):
    """Decode every ENGINE_REPLY the engine sent, in send order."""
    replies = []
    for call in engine.socket_for_receiving_requests.send_multipart.call_args_list:
        frames = call.args[0]
        header, _ = msgpack.unpackb(frames[0], raw=False)
        assert header == Headers.ENGINE_REPLY.value
        replies.extend(msgpack.unpackb(frame, raw=False) for frame in frames[1:])
    return replies


def _reply_engine(stager):
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine.local_metadata_ledger_enabled = False
    engine.local_metadata_ledger = {}
    engine.payload_stager = stager
    engine._staging_tasks = set()
    engine.socket_for_receiving_requests = mock.Mock()
    return engine


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stager", "streaming", "expected_offloaded"),
    [
        (None, False, False),
        ("records", False, True),
        ("records", True, False),
        ("raises", False, False),
        # Metadata that cannot be serialized breaks the reply after a successful write.
        ("unsendable", False, "failed_reply"),
        # A reply that cannot be built even without the metadata.
        ("unserializable", False, "exit"),
    ],
)
async def test_payload_offload_stages_only_eligible_completed_replies(
    stager, streaming, expected_offloaded
):
    """A stager offloads completed non-streaming replies only.

    Failed and streaming requests are neither staged nor stripped, and replies are untouched
    without a stager or when its write raises. A staged reply that cannot be sent is
    replaced by a FAILED reply, or exits the process if even that fails, so the client is
    never left waiting. An offloaded reply never carries the prompt
    tensors, even when the request opted into return_prompt_tokens (the stager holds the
    prompt ids); a reply that is not offloaded still honours the opt-in. The ledger is a
    separate mechanism and stays off here.
    """
    stager_kind = stager
    if stager is not None:
        stager = _RecordingStager(
            error=RuntimeError("write failed") if stager == "raises" else None,
            response_metadata={"coords": object()} if stager == "unsendable" else None,
        )
    engine = _reply_engine(stager)
    completed = _reply_request(
        "chatcmpl-ok",
        Status.COMPLETED,
        [-0.5, -0.25],
        streaming=streaming,
        return_prompt_tokens=True,
    )
    failed = _reply_request("chatcmpl-failed", Status.FAILED, None)

    if stager_kind == "unserializable":
        engine._serialize_finished_request = mock.Mock(side_effect=RuntimeError("bad request"))

    with mock.patch("megatron.core.utils.sys.exit") as exit_process:
        engine._send_requests_to_coordinator([completed, failed])
        await engine._drain_staging_tasks()

    wires = {wire["uid"]: wire for wire in _sent_replies(engine)}
    assert wires["chatcmpl-failed"]["payload_offloaded"] is False
    if expected_offloaded == "exit":
        exit_process.assert_called_once_with(1)
        assert "chatcmpl-ok" not in wires
        return
    exit_process.assert_not_called()
    if expected_offloaded == "failed_reply":
        ok_wire = wires["chatcmpl-ok"]
        assert ok_wire["status"] == Status.FAILED.name
        assert ok_wire["payload_offloaded"] is False
        assert ok_wire["payload_stage_metadata"] == {}
        return
    ok_wire = wires["chatcmpl-ok"]
    assert engine.local_metadata_ledger == {}
    assert ok_wire["payload_offloaded"] is expected_offloaded
    if expected_offloaded:
        ((uid, payload),) = engine.payload_stager.staged
        assert uid == "chatcmpl-ok"
        assert payload.prompt_tokens.tolist() == [1, 2, 3]
        assert payload.generated_token_ids == [10, 11]
        assert payload.generated_log_probs == [-0.5, -0.25]
        assert ok_wire["payload_offloaded"] is True and ok_wire["generated_log_probs"] is None
        for prompt_field in ("prompt_tokens", "remaining_prompt_tokens"):
            assert ok_wire[prompt_field] is None, prompt_field
    else:
        assert not getattr(engine.payload_stager, "staged", [])
        assert ok_wire["generated_log_probs"] == [-0.5, -0.25]
        assert ok_wire["payload_stage_metadata"] == {}
        unwrapped = unwrap_serialized_tensors(ok_wire)
        assert unwrapped["prompt_tokens"] == [1, 2, 3]
        assert unwrapped["remaining_prompt_tokens"] == [1, 2, 3]
    # prompt_length is always reported; generated token ids stay on the wire, and the drop is
    # wire-only: the request keeps its prompt and log probs.
    assert ok_wire["prompt_length"] == 3
    assert ok_wire["generated_tokens"] == [10, 11]
    assert completed.generated_log_probs == [-0.5, -0.25]
    assert completed.prompt_tokens.tolist() == [1, 2, 3]
    if stager is None:
        assert engine._staging_log_suffix() == ""


@pytest.mark.asyncio
async def test_finished_request_record_is_built_once_for_ledger_and_stager():
    """With both the ledger and a stager on, one FinishedRequestRecord per completed request
    is shared by both; failed requests build none."""
    engine = _reply_engine(_RecordingStager())
    engine.local_metadata_ledger_enabled = True
    completed = _reply_request("chatcmpl-ok", Status.COMPLETED, [-0.5, -0.25])
    failed = _reply_request("chatcmpl-failed", Status.FAILED, None)

    with mock.patch.object(
        FinishedRequestRecord, "from_request", wraps=FinishedRequestRecord.from_request
    ) as from_request:
        engine._send_requests_to_coordinator([completed, failed])
        await engine._drain_staging_tasks()

    from_request.assert_called_once_with(completed)
    record = engine.local_metadata_ledger["chatcmpl-ok"]
    assert record is engine.payload_stager.finished_metadata
    assert record.num_evictions == 0
    ((uid, _),) = engine.payload_stager.staged
    assert uid == "chatcmpl-ok"


class _BlockingStager:
    """RequestPayloadStager test double whose write sets ``started``, then blocks until
    ``release`` is set."""

    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()
        self.threads = []

    def stage(self, uid, payload, *, finished_metadata, offload_params=None):
        self.threads.append(threading.current_thread())
        self.started.set()
        assert self.release.wait(timeout=10)
        return RequestPayloadStageResult(response_metadata={"ng_commit_coords": {"uid": uid}})


@pytest.mark.asyncio
async def test_slow_stager_does_not_block_the_engine_loop(caplog):
    """stage() runs off the engine loop.

    _send_requests_to_coordinator returns while the writes are still running and other
    replies go out at once. The step log reports the backlog and its peak since the last
    log line. Shutdown waits for in-flight writes, logs how many it waited for (and is
    silent when there are none), and each staged reply carries the stager's metadata.
    """
    stager = _BlockingStager()
    engine = _reply_engine(stager)
    drain_logger = dynamic_engine_coordinator.logger.name

    def drain_messages():
        return [
            r.getMessage() for r in caplog.records if "in-flight payload staging" in r.getMessage()
        ]

    with caplog.at_level(logging.INFO, logger=drain_logger):
        await engine._drain_staging_tasks()
    assert drain_messages() == []

    with mock.patch.object(
        OffloadedRequestPayload, "from_request", wraps=OffloadedRequestPayload.from_request
    ) as from_request:
        engine._send_requests_to_coordinator(
            [
                _reply_request("chatcmpl-a", Status.COMPLETED, [-0.5, -0.25]),
                _reply_request("chatcmpl-failed", Status.FAILED, None),
                _reply_request("chatcmpl-b", Status.COMPLETED, [-0.5, -0.25]),
            ]
        )
        # Payloads are copied to host during bookkeeping, before any staging task runs.
        assert from_request.call_count == 2
    assert await asyncio.to_thread(stager.started.wait, 10)

    # A write is still blocked, yet the engine already moved on.
    assert [wire["uid"] for wire in _sent_replies(engine)] == ["chatcmpl-failed"]
    assert stager.threads[0] is not threading.current_thread()
    assert engine._staging_log_suffix() == " ... payload staging: in-flight 2, peak 2"

    # Release only once draining is underway, so the drain has to wait for both writes.
    asyncio.get_running_loop().call_soon(stager.release.set)
    with caplog.at_level(logging.INFO, logger=drain_logger):
        await engine._drain_staging_tasks()

    (message,) = drain_messages()
    assert message.startswith("Waiting for 2 in-flight payload staging task(s) before shutdown")
    assert not engine._staging_tasks
    staged = {wire["uid"]: wire for wire in _sent_replies(engine)[1:]}
    assert sorted(staged) == ["chatcmpl-a", "chatcmpl-b"]
    for uid, wire in staged.items():
        assert wire["payload_offloaded"] is True
        assert wire["generated_log_probs"] is None
        assert wire["payload_stage_metadata"] == {"ng_commit_coords": {"uid": uid}}
    # The peak resets at each log line, to the backlog at that moment.
    assert engine._staging_log_suffix() == " ... payload staging: in-flight 0, peak 2"
    assert engine._staging_log_suffix() == " ... payload staging: in-flight 0, peak 0"


def _submit_request_message(request_id, sampling_params, prompt, offload_params):
    """A SUBMIT_REQUEST as the coordinator forwards it: metadata, prompt, media, offload."""
    return [
        msgpack.packb([Headers.SUBMIT_REQUEST.value, request_id, sampling_params, None]),
        msgpack.packb(prompt, use_bin_type=True),
        msgpack.packb(None, use_bin_type=True),
        msgpack.packb(offload_params, use_bin_type=True),
    ]


@pytest.mark.parametrize("offload_params", [None, {"destination": "payload-store"}])
def test_schedule_kv_handoff_preserves_optional_offload_metadata(offload_params):
    params = SamplingParams(num_tokens_to_generate=2)
    kv_meta = {"resume_tokens": [99]}
    message = [
        msgpack.packb([Headers.SUBMIT_REQUEST_WITH_KV.value, 42, params.serialize(), kv_meta]),
        msgpack.packb([3, 4]),
        msgpack.packb([7]),
    ]
    if offload_params is not None:
        message.append(msgpack.packb(offload_params))
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine.rank, engine.use_coordinator, engine.is_mp_coordinator = 1, True, True
    engine.requests, engine.failed_request_ids = {}, []
    engine.add_request_with_kv_handoff = mock.Mock()
    engine.socket_for_receiving_requests = mock.Mock()
    engine.socket_for_receiving_requests.recv_multipart.side_effect = [
        message,
        dynamic_engine_coordinator.zmq.Again,
    ]
    engine.model_parallel_publisher_socket, engine._pending_signals = mock.Mock(), deque()
    engine.local_metadata_ledger_enabled = False
    engine._drain_handoff_completion_notifications = mock.Mock(return_value=[])
    engine._collect_failed_requests = mock.Mock(return_value=[])

    assert engine.schedule_requests() == 1
    engine.add_request_with_kv_handoff.assert_called_once_with(
        42, [3, 4], params, kv_meta, [7], offload_params=offload_params
    )


@pytest.mark.parametrize(
    "resumed",
    [
        None,
        ResumedGeneration(
            [7, 8],
            8,
            log_probs=[-0.5, -0.25],
            prompt_log_probs=[-1.0],
            policy_epoch=[(0, 3), (5, 4)],
            kv_cache_epoch=[(0, 3)],
            num_evictions=2,
            finish_reason="stop",
            generated_top_n_logprobs=[{"7": -0.5}, {"8": -0.25}],
            acceptance_step_lengths=[1, 1],
        ),
    ],
    ids=["prompt", "resumed-generation"],
)
def test_engine_prepares_prompt_before_model_parallel_broadcast(resumed):
    """Rank zero rewrites only the prompt and offload frames; a resume the preparer wrote under
    its reserved key rides the offload frame untouched and reads back whole."""

    class _Preparer:
        def prepare_prompt(self, prompt, *, offload_params=None):
            metadata = dict(offload_params or {})
            metadata["prepared"] = True
            if resumed is not None:
                metadata[RESUMED_GENERATION_FIELD] = resumed.to_wire()
            return RequestPromptPreparationResult(prompt=[1, 2, *prompt], offload_params=metadata)

    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine.prompt_preparer = _Preparer()
    sampling_params = SamplingParams(temperature=0.5).serialize()
    message = _submit_request_message(
        17, sampling_params, [3, 4], {"ng_capture": {"rollout_id": "r0"}}
    )

    prepared = engine._prepare_submit_request_message(message)

    # Only the prompt and offload frames are rewritten; the metadata frame is
    # the very object that came off the wire, never repacked.
    assert prepared[0] is message[0]
    assert msgpack.unpackb(prepared[1], raw=False) == [1, 2, 3, 4]
    assert prepared[2] is message[2]
    params = msgpack.unpackb(prepared[3], raw=False)
    wire = params.pop(RESUMED_GENERATION_FIELD, None)
    assert params == {"ng_capture": {"rollout_id": "r0"}, "prepared": True}
    assert (wire if wire is None else ResumedGeneration.from_wire(wire)) == resumed


def test_engine_skips_prompt_preparation_without_offload_params():
    """A None offload frame passes through with no frame decoded and no preparer call."""

    class _Preparer:
        def prepare_prompt(self, prompt, *, offload_params=None):
            raise AssertionError("preparer must not run without offload params")

    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine.prompt_preparer = _Preparer()
    undecodable = b"\xc1not-valid-msgpack"
    message = [undecodable, undecodable, undecodable, msgpack.packb(None, use_bin_type=True)]

    assert engine._prepare_submit_request_message(message) is message


# Scored as a request returning log probs and two top-N alternatives asks, emitted in one step.
_SCORED = dict(
    log_probs=[-0.5, -0.25],
    generated_top_n_logprobs=[{"7": -0.5, "1": -0.9}, {"8": -0.25, "1": -0.8}],
    acceptance_step_lengths=[2],
)
_STAMPED = dict(policy_epoch=[(0, 3), (3, 4)], kv_cache_epoch=[(0, 3), (3, 4)])
# An epoch change before any token was generated sits on the prompt's last token, the only
# place a resume without tokens can carry one (the text prompt below has three tokens).
_STAMPED_EMPTY = dict(policy_epoch=[(0, 3), (2, 4)], kv_cache_epoch=[(0, 3), (2, 4)])
_FILLED = ResumedGeneration(
    [7, 8, 9, 10, 11, 12],
    6,
    log_probs=[-0.1] * 6,
    # A prompt of P tokens scores P - 1 positions (the first has no predecessor).
    prompt_log_probs=[-1.0, -1.1],
    policy_epoch=[(0, 7)],
    kv_cache_epoch=[(0, 6)],
    num_evictions=2,
    finish_reason="length",
    prompt_top_n_logprobs=[{"p": -1.0}, {"p": -1.1}],
    generated_top_n_logprobs=[{str(t): -0.1} for t in range(7, 13)],
    acceptance_step_lengths=[1, 3, 2],
)
# The same generation ended by a stop string it kept: only the saved reason tells this
# budget-filled replay apart from a length stop.
_FILLED_BY_STOP = replace(_FILLED, finish_reason="stop")
# A preparer's wire form that lost a field: refused as it is rebuilt, not as it is admitted.
_UNREADABLE = ResumedGeneration([7, 8], 6, **_SCORED, **_STAMPED).to_wire()
del _UNREADABLE["token_ids"]
# A finished generation with the routing of its six-token sequence, all but the last token's:
# the length of the expanded multimodal prompt, one more than the text prompt's.
_ROUTED = ResumedGeneration(
    [7, 8],
    7,
    finish_reason="stop",
    routing_indices=np.arange(10, dtype=np.int32).reshape(5, 1, 2),
    **_SCORED,
    **_STAMPED,
)
# A cut generation with the routing of its five-token text sequence: carried on the resumed
# prefix, kept through a snapshot, and left for the continuation to extend.
_ROUTED_CONTINUED = ResumedGeneration(
    [7, 8], 6, routing_indices=np.arange(8, dtype=np.int32).reshape(4, 1, 2), **_SCORED, **_STAMPED
)


def _engine_for_resumes(max_sequence_length=32):
    """A mock VLM engine at epoch 9 that admits text and compact multimodal prompts."""
    engine, wrapper = _build_mock_vlm_engine(torch.ones(2, 4))
    wrapper.expand_image_tokens.return_value = ([[10, -1, -1, 20]], [[None, 0, 1, None]])
    engine.context.max_sequence_length = max_sequence_length
    engine.context.max_tokens, engine.context.num_speculative_tokens = 32, 0
    engine.context.kv_block_allocator.pool_size = 8
    engine._generation_epoch, engine.rank = 9, 1
    engine.requests, engine.waiting_request_ids, engine.failed_request_ids = {}, deque(), []
    engine.use_coordinator = engine.enable_chunked_prefill = False
    engine.materialize_only_last_token_logits = False
    engine.finished_request_count = 0
    engine.stop_word_finished_request_ids, engine.stop_word_being_finished_ids = set(), set()
    engine.controller.terminating_token_ids.return_value = frozenset()
    # No routing replay: snapshots read no routing.
    engine.context.kv_block_allocator.routing_replay.has_data.return_value = False
    engine._loop = asyncio.new_event_loop()
    return engine


def _resume(engine, wire, media):
    """Admit the three-token prompt with a resume under its reserved key, as every rank does."""
    with mock.patch.object(torch.cuda, "current_device", return_value=torch.device("cpu")):
        return engine.add_request(
            1,
            [10, 42, 20],
            SamplingParams(
                num_tokens_to_generate=6, termination_id=0, return_log_probs=True, top_n_logprobs=2
            ),
            offload_params={"ng_capture": "c", RESUMED_GENERATION_FIELD: wire},
            **media,
        )


@pytest.mark.parametrize(
    ("multimodal", "resumed", "outcome"),
    [
        (False, ResumedGeneration([7, 8], 6, policy_epoch=[(0, 9)], **_SCORED), None),
        (False, ResumedGeneration([7, 8], 5, **_SCORED, **_STAMPED), None),
        (False, _ROUTED_CONTINUED, None),
        (True, ResumedGeneration([7, 8], 6, policy_epoch=[(0, 3), (5, 4)], **_SCORED), None),
        (True, _ROUTED, None),
        (False, _FILLED, None),
        (False, _FILLED_BY_STOP, None),
        (False, ResumedGeneration([], 5, **_STAMPED_EMPTY), "fresh"),
        (
            False,
            ResumedGeneration(
                [],
                6,
                log_probs=[],
                generated_top_n_logprobs=[],
                finish_reason="stop",
                **_STAMPED_EMPTY,
            ),
            None,
        ),
        (False, _UNREADABLE, "wire is malformed: KeyError: 'token_ids'"),
        (
            False,
            ResumedGeneration([7, 8], 6, **_STAMPED),
            "carries no log probs for a request that returns them",
        ),
        (
            False,
            ResumedGeneration([7, 8], 6, log_probs=[-0.5, -0.25], **_STAMPED),
            "carries no top-N log probs for a request that returns them",
        ),
        (
            False,
            ResumedGeneration([7, 8], 6, **_SCORED),
            "carries no policy epoch for an engine that stamps one",
        ),
        (
            False,
            ResumedGeneration([7, 8], 6, policy_epoch=[(0, 3), (9, 4)], **_SCORED),
            "has policy_epoch boundaries outside the sequence it resumes",
        ),
        (
            False,
            ResumedGeneration([7, 8], 6, policy_epoch=[(0, 3), (1, 4)], **_SCORED),
            "has policy_epoch boundaries outside the sequence it resumes",
        ),
        (
            False,
            ResumedGeneration(
                [7, 8], 6, policy_epoch=[(0, 3)], kv_cache_epoch=[(0, 3), (9, 4)], **_SCORED
            ),
            "has kv_cache_epoch boundaries outside the sequence it resumes",
        ),
        (False, _ROUTED, "has routing indices for 5 tokens of a sequence of 5"),
        (False, ResumedGeneration([7, 8], 6, **_SCORED, **_STAMPED), "overflow"),
    ],
    ids=[
        "text-continued-same-epoch-without-kv",
        "text-continued-under-the-banked-budget",
        "text-continued-with-routing",
        "multimodal-continued-without-kv",
        "multimodal-served-under-the-banked-budget",
        "text-served-budget-filled",
        "text-served-budget-filled-by-a-stop-string",
        "no-tokens-admitted-fresh",
        "no-tokens-served-empty",
        "unreadable-refused",
        "unscored-refused",
        "untopped-refused",
        "unstamped-refused",
        "stamped-past-the-generation-refused",
        "stamped-inside-the-prompt-refused",
        "kv-stamped-past-the-generation-refused",
        "routed-off-the-sequence-refused",
        "overflow-fails-as-admission",
    ],
)
def test_admit_resumed_generation(multimodal, resumed, outcome):
    """add_request admits a resume on the request as built, under the banked budget rather than
    the request's; a resume's boundaries are the engine's own, counted on the expanded prompt,
    and are kept as they are; one with nothing generated yet is admitted fresh, or served empty
    when the preparer says it ended; a served one ends for the reason it saved; a refusal, of a
    wire that does not read back, of what the
    payload lacks or of a stamp off the sequence, names its reason and leaves the request as it
    was; a continued request snapshots whole and resumes again unchanged."""
    engine = _engine_for_resumes(max_sequence_length=2 if outcome == "overflow" else 32)
    wire = resumed if isinstance(resumed, dict) else resumed.to_wire()
    media = (
        {"imgs": torch.ones(1, 2, 4), "imgs_sizes": torch.tensor([[2, 2]])} if multimodal else {}
    )
    future = _resume(engine, wire, media)
    prompt = [10, 99, 99, 20] if multimodal else [10, 42, 20]

    if outcome == "fresh":
        (admitted,) = engine.requests[1].record.requests
        assert list(engine.waiting_request_ids) == [1]
        assert admitted.status == Status.ACTIVE_AND_GENERATING_TOKENS
        assert (admitted.generated_tokens, admitted.offload_params) == ([], {"ng_capture": "c"})
        assert admitted.sampling_params.num_tokens_to_generate == resumed.num_tokens_to_generate
        assert (admitted.policy_epoch, admitted.kv_cache_epoch) == ([(0, 9)], [(0, 9)])
        assert FinishedRequestRecord.from_request(admitted).num_evictions == 0
        engine._loop.close()
        return
    if outcome:
        failed = future.result()
        (error,) = [
            e.payload
            for e in failed.events
            if e.type is DynamicInferenceEventType.ERROR_NONTRANSIENT
        ]
        reason = failed.offload_params.pop(
            dynamic_engine_requests._PROMPT_PREPARATION_ERROR_FIELD, None
        )
        assert failed.status == Status.FAILED and engine.failed_request_ids == [1]
        assert not engine.waiting_request_ids and failed.offload_params == {"ng_capture": "c"}
        if outcome == "overflow":  # a valid resume, admitted and failed as any request is
            assert isinstance(error, MaxSequenceLengthOverflowError) and reason is None
        else:  # refused before the request was touched
            assert isinstance(error, PromptPreparationError) and reason in str(error)
            assert reason == f"resumed generation {outcome}"
            assert failed.generated_tokens == []
            assert failed.sampling_params.num_tokens_to_generate == 6
        engine._loop.close()
        return
    if resumed.finish_reason is not None:
        completed = future.result()
        payload = OffloadedRequestPayload.from_request(completed)
        engine.context.remove_vlm_request_data.assert_called_once_with(1)
        assert completed.status == Status.COMPLETED and engine.requests == {}
        assert not engine.waiting_request_ids and completed.offload_params == {"ng_capture": "c"}
        assert completed.sampling_params.num_tokens_to_generate == resumed.num_tokens_to_generate
        reason = resumed.finish_reason  # served as saved, never re-derived
        assert completed.finish_reason == reason
        assert (payload.prompt_tokens.tolist(), payload.generated_token_ids) == (
            prompt,
            resumed.token_ids,
        )
        assert (payload.generated_log_probs, payload.prompt_log_probs) == (
            resumed.log_probs,
            resumed.prompt_log_probs,
        )
        assert (payload.generated_top_n_logprobs, payload.prompt_top_n_logprobs) == (
            resumed.generated_top_n_logprobs,
            resumed.prompt_top_n_logprobs,
        )
        assert payload.acceptance_step_lengths == resumed.acceptance_step_lengths
        assert (payload.routing_indices is None) is (resumed.routing_indices is None)
        if resumed.routing_indices is not None:
            assert np.array_equal(payload.routing_indices, resumed.routing_indices)
        assert (payload.media_tensors is None) is not multimodal
        assert FinishedRequestRecord.from_request(completed) == FinishedRequestRecord(
            resumed.policy_epoch,
            resumed.kv_cache_epoch,
            resumed.num_evictions,
            resumed.num_tokens_to_generate,
            reason,
        )
        engine._loop.close()
        return
    record = engine.requests[1].record
    continuation = record[-1]
    assert list(engine.waiting_request_ids) == [1] and len(record.requests) == 2
    assert continuation.status == Status.ACTIVE_AND_GENERATING_TOKENS
    engine.context.remove_vlm_request_data.assert_not_called()
    assert isinstance(continuation, DynamicVLMInferenceRequest) is multimodal
    assert (record[0].generated_tokens, record[0].generated_log_probs) == (
        resumed.token_ids,
        resumed.log_probs,
    )
    assert (record[0].generated_top_n_logprobs, record[0].acceptance_step_lengths) == (
        resumed.generated_top_n_logprobs,
        resumed.acceptance_step_lengths,
    )
    routed = resumed.routing_indices is not None
    assert (record[0].routing_indices is not None) is routed
    assert not routed or np.array_equal(record[0].routing_indices, resumed.routing_indices)
    assert continuation.prompt_tokens.tolist() == [*prompt, *resumed.token_ids]
    banked = resumed.num_tokens_to_generate  # replaces the request's 6
    assert record[0].sampling_params.num_tokens_to_generate == banked
    assert continuation.sampling_params.num_tokens_to_generate == banked - len(resumed.token_ids)
    assert continuation.offload_params == {"ng_capture": "c"}
    boundaries = resumed.policy_epoch
    restamp = [] if boundaries[-1][1] == 9 else [(len(prompt) + len(resumed.token_ids) - 1, 9)]
    assert (
        continuation.policy_epoch == [*boundaries, *restamp] and continuation.kv_cache_epoch is None
    )
    assert (
        FinishedRequestRecord.from_request(record.merge()).num_evictions
        == resumed.num_evictions + 1
    )
    # The admitted request snapshots whole and, resumed again on a fresh engine of the same epoch,
    # keeps its prompt and stamps: the round trip a framework performs at a restart.
    (snapshot,) = engine._loop.run_until_complete(engine.snapshot_live_requests())
    assert (snapshot.payload.prompt_tokens.tolist(), snapshot.record.policy_epoch) == (
        prompt,
        continuation.policy_epoch,
    )
    assert (
        snapshot.payload.generated_top_n_logprobs,
        snapshot.payload.acceptance_step_lengths,
    ) == (resumed.generated_top_n_logprobs, resumed.acceptance_step_lengths)
    assert (snapshot.payload.routing_indices is not None) is routed
    again = _engine_for_resumes()
    _resume(again, ResumedGeneration.from_snapshot(snapshot).to_wire(), media)
    resumed_again = again.requests[1].record[-1]
    assert resumed_again.prompt_tokens.tolist() == continuation.prompt_tokens.tolist()
    assert resumed_again.policy_epoch == continuation.policy_epoch
    assert again.requests[1].record[0].generated_top_n_logprobs == resumed.generated_top_n_logprobs
    assert not routed or np.array_equal(
        again.requests[1].record[0].routing_indices, resumed.routing_indices
    )
    engine._loop.close()
    again._loop.close()


def test_engine_defers_expanded_multimodal_stitching_past_prompt_preparer():
    class _Preparer:
        def prepare_prompt(self, prompt, *, offload_params=None):
            raise AssertionError("expanded multimodal stitching must run after media expansion")

    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine.prompt_preparer = _Preparer()
    params = {PREFIX_MEDIA_COUNT_FIELD: 1, PREFIX_EXPANDED_TOKEN_COUNT_FIELD: 7}
    message = _submit_request_message(
        17, SamplingParams(temperature=0.5).serialize(), [10, 99, 99, 20, 7, 8, 2, 30], params
    )

    assert engine._prepare_submit_request_message(message) is message


def test_engine_prompt_preparer_materializes_deferred_multimodal_prefix():
    class _Preparer:
        def prepare_prompt(self, prompt, *, offload_params=None):
            assert prompt == [10, 42, 2, 20, 2, 30, 42]
            assert offload_params[PREFIX_MEDIA_COUNT_FIELD] == 1
            assert offload_params["template_prefix_token_ids"] == [10, 42, 2, 20, 2]
            return RequestPromptPreparationResult(
                prompt=[100, 99, 99, 101, 200, 2, 30, 42],
                offload_params={
                    **offload_params,
                    PREFIX_EXPANDED_TOKEN_COUNT_FIELD: 6,
                    "stager_metadata": {"key": "value"},
                },
            )

    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine.prompt_preparer = _Preparer()
    params = {
        PREFIX_EOS_TOKEN_ID_FIELD: [2],
        PREFIX_MEDIA_COUNT_FIELD: 1,
        "template_prefix_token_ids": [10, 42, 2, 20, 2],
    }
    message = _submit_request_message(
        17, SamplingParams(temperature=0.5).serialize(), [10, 42, 2, 20, 2, 30, 42], params
    )

    prepared = engine._prepare_submit_request_message(message)
    prepared_params = msgpack.unpackb(prepared[3], raw=False)
    stitching_metadata, remaining = (
        dynamic_engine_multimodal._take_expanded_prefix_stitching_metadata(prepared_params)
    )

    assert msgpack.unpackb(prepared[1], raw=False) == [100, 99, 99, 101, 200, 2, 30, 42]
    assert stitching_metadata == {PREFIX_MEDIA_COUNT_FIELD: 1, PREFIX_EXPANDED_TOKEN_COUNT_FIELD: 6}
    assert remaining == {"stager_metadata": {"key": "value"}}


@pytest.mark.parametrize(
    "bad_result",
    [dict(prompt=[np.int64(1), 3, 4]), dict(offload_params={"embedding": torch.tensor([1.0])})],
    ids=["numpy_prompt", "tensor_in_params"],
)
def test_engine_fails_request_when_prepared_prompt_is_not_serializable(bad_result):
    """An unserializable preparer result fails the request instead of killing rank 0: the
    original prompt and params are broadcast with the error field and no resume."""

    class _Preparer:
        def prepare_prompt(self, prompt, *, offload_params=None):
            params = dict(bad_result.get("offload_params", offload_params or {}))
            # The failing preparer also hands back a resume; the rebuilt error
            # frame must not carry it.
            params[RESUMED_GENERATION_FIELD] = ResumedGeneration([7], 2).to_wire()
            return RequestPromptPreparationResult(
                prompt=bad_result.get("prompt", prompt), offload_params=params
            )

    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine.prompt_preparer = _Preparer()
    sampling_params = SamplingParams(temperature=0.5).serialize()
    original_params = {"ng_capture": {"rollout_id": "r0"}}
    message = _submit_request_message(17, sampling_params, [3, 4], original_params)

    prepared = engine._prepare_submit_request_message(message)
    offload_params = msgpack.unpackb(prepared[3], raw=False)

    assert prepared[0] is message[0]
    assert msgpack.unpackb(prepared[1], raw=False) == [3, 4]
    assert prepared[2] is message[2]
    assert offload_params["ng_capture"] == {"rollout_id": "r0"}
    assert RESUMED_GENERATION_FIELD not in offload_params
    assert offload_params[dynamic_engine_requests._PROMPT_PREPARATION_ERROR_FIELD].startswith(
        "TypeError: "
    )


@pytest.mark.parametrize(
    "malformed",
    [
        pytest.param(
            [
                msgpack.packb([Headers.SUBMIT_REQUEST.value, 41, {}, None, {"k": "v"}]),
                msgpack.packb([1], use_bin_type=True),
                msgpack.packb(None, use_bin_type=True),
                msgpack.packb(None, use_bin_type=True),
            ],
            id="offload_params_in_metadata",
        ),
        pytest.param(
            [
                msgpack.packb([Headers.SUBMIT_REQUEST.value, 41, {}, None]),
                msgpack.packb([1], use_bin_type=True),
                msgpack.packb(None, use_bin_type=True),
            ],
            id="missing_offload_frame",
        ),
    ],
)
def test_schedule_requests_drops_malformed_submit_request(malformed, caplog):
    """A malformed SUBMIT_REQUEST is dropped, and the next request in the batch still admits.

    schedule_requests runs the same broadcast list on every MP rank, so raising
    here would take the whole engine down for one version-skewed client, while a
    drop is collective: every rank skips the same message.
    """
    params = SamplingParams(num_tokens_to_generate=1, termination_id=-1)
    good = _submit_request_message(42, params.serialize(), [3, 4], {"ng_capture": {"r": "0"}})
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine.prompt_preparer = None
    engine.rank, engine.use_coordinator, engine.is_mp_coordinator = 1, True, True
    engine.requests, engine.failed_request_ids = {}, []
    engine.add_request = mock.Mock()
    engine._fail_submission = mock.Mock()
    socket = engine.socket_for_receiving_requests = mock.Mock()
    socket.recv_multipart.side_effect = [malformed, good, dynamic_engine_coordinator.zmq.Again]
    engine.model_parallel_publisher_socket, engine._pending_signals = mock.Mock(), deque()
    engine.local_metadata_ledger_enabled = False
    engine._drain_handoff_completion_notifications = mock.Mock(return_value=[])
    engine._collect_failed_requests = mock.Mock(return_value=[])

    with caplog.at_level(logging.WARNING, logger=dynamic_engine_coordinator.logger.name):
        assert engine.schedule_requests() == 2

    assert "dropping malformed SUBMIT_REQUEST" in caplog.text
    engine._fail_submission.assert_not_called()
    engine.add_request.assert_called_once()
    args, kwargs = engine.add_request.call_args
    assert args[0] == 42 and args[1] == [3, 4]
    assert kwargs == {"offload_params": {"ng_capture": {"r": "0"}}}
    # Both messages, dropped or not, were still broadcast to the other MP ranks.
    broadcast = engine.model_parallel_publisher_socket.send_multipart.call_args.args[0]
    assert msgpack.unpackb(broadcast[1], raw=False) == [len(malformed), len(good)]


def test_handle_failed_request_releases_vlm_request_data():
    """Media registered before admission is dropped when the request fails."""
    loop = asyncio.new_event_loop()
    entry = _make_request_entry(loop, 42, None, resolve=False)
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine.requests = {42: entry}
    engine.failed_request_ids = []
    engine.rank, engine.use_coordinator = 1, False
    engine.context = mock.Mock()

    engine._handle_failed_request(42)

    engine.context.remove_vlm_request_data.assert_called_once_with(42)
    assert (entry.future.result().status, engine.failed_request_ids) == (Status.FAILED, [42])
    loop.close()


def test_streaming_partials_buffer_until_token_interval():
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine._partial_emit_lengths = {}
    request = types.SimpleNamespace(
        generated_tokens=[11, 12],
        generated_log_probs=None,
        sampling_params=SamplingParams(
            streaming=True, streaming_interval=3, return_log_probs=False
        ),
    )
    engine.requests = {7: types.SimpleNamespace(record=[request])}
    engine.socket_for_receiving_requests = mock.Mock()

    engine._try_send_streaming_partials()

    engine.socket_for_receiving_requests.send_multipart.assert_not_called()
    assert engine._partial_emit_lengths == {}

    request.generated_tokens.append(13)
    engine._try_send_streaming_partials()

    engine.socket_for_receiving_requests.send_multipart.assert_called_once()
    assert engine._partial_emit_lengths == {7: 3}


def _collect_streamed_partials(engine, streamed):
    """Run `_try_send_streaming_partials` and accumulate its frames per request id."""
    engine.socket_for_receiving_requests.send_multipart.reset_mock()
    engine._try_send_streaming_partials()
    for call in engine.socket_for_receiving_requests.send_multipart.call_args_list:
        for frame in call.args[0][1:]:
            partial = msgpack.unpackb(frame, raw=False)
            out = streamed.setdefault(
                partial["request_id"], {"tokens": [], "log_probs": [], "top_n": []}
            )
            out["tokens"].extend(partial["new_tokens"])
            out["log_probs"].extend(partial.get("new_log_probs", []))
            out["top_n"].extend(partial.get("new_top_n_logprobs", []))


@pytest.mark.parametrize("streaming_interval", [1, 3])
@pytest.mark.parametrize("stop_word_holdback", [False, True])
def test_streaming_partials_continue_across_checkpoint(streaming_interval, stop_word_holdback):
    """Streaming must stay aligned with `record.merge()` across an eviction checkpoint.

    Eviction (and recompute on suspend) calls `record.checkpoint()`, which appends
    a new segment whose prompt absorbs the earlier generations and whose
    `generated_tokens` restart at 0. The stream offset is tracked over the whole
    record, so indexing only the latest segment with it skips the first
    `already` tokens generated after the resume.
    """
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine._partial_emit_lengths = {}
    engine.socket_for_receiving_requests = mock.Mock()

    request = DynamicInferenceRequest(
        request_id=7,
        prompt_tokens=torch.tensor([1, 2, 3], dtype=torch.int64),
        sampling_params=SamplingParams(
            num_tokens_to_generate=21,
            termination_id=-1,
            streaming=True,
            streaming_interval=streaming_interval,
            return_log_probs=True,
            skip_prompt_log_probs=True,
        ),
        stop_word_ids=[[900, 901, 902]] if stop_word_holdback else None,
    )
    record = DynamicInferenceRequestRecord.from_request(request)
    engine.requests = {7: RequestEntry(record=record, future=None)}

    def generate(token):
        segment = record[-1]
        segment.generated_tokens.append(token)
        if segment.generated_log_probs is None:
            segment.generated_log_probs = []
            segment.generated_top_n_logprobs = []
        segment.generated_log_probs.append(-token / 100.0)
        segment.generated_top_n_logprobs.append({str(token): -token / 100.0})

    streamed = {}
    next_token = 100
    # Two evictions: 5 tokens, then 4 (fewer than already streamed), then 12.
    segment_lengths = (5, 4, 12)
    for segment_length in segment_lengths:
        for _ in range(segment_length):
            generate(next_token)
            next_token += 1
            _collect_streamed_partials(engine, streamed)
        if segment_length != segment_lengths[-1]:
            record.checkpoint()
            # Nothing new to send right after a checkpoint.
            _collect_streamed_partials(engine, streamed)

    merged = record.merge()
    assert len(record.requests) == 3
    assert merged.generated_tokens == list(range(100, 121))
    out = streamed[7]
    sent = len(out["tokens"])
    assert out["tokens"] == merged.generated_tokens[:sent]
    # Holdback / interval may keep a tail unsent; the final reply carries it.
    holdback = 2 if stop_word_holdback else 0
    assert sent >= len(merged.generated_tokens) - holdback - (streaming_interval - 1)
    assert sent == engine._partial_emit_lengths[7]
    assert out["log_probs"] == merged.generated_log_probs[:sent]
    assert out["top_n"] == merged.generated_top_n_logprobs[:sent]


def _generated_event_tokens(request):
    return [
        event.payload["token_id"]
        for event in request.events
        if event.type == DynamicInferenceEventType.GENERATED_TOKEN
    ]


def test_stop_word_strip_across_decode_steps_trims_stored_metadata():
    """A multi-token stop spanning decode steps strips earlier token metadata too."""
    request = DynamicInferenceRequest(
        request_id=31,
        prompt_tokens=torch.tensor([1, 2, 3, 4]),
        sampling_params=SamplingParams(
            num_tokens_to_generate=8,
            return_log_probs=True,
            top_n_logprobs=1,
            skip_prompt_log_probs=True,
            detokenize_stop_sequence=False,
        ),
        stop_word_ids=[[8, 9]],
        generated_tokens=[10, 8],
        generated_log_probs=[-0.1, -0.2],
        generated_top_n_logprobs=[{"10": -0.1}, {"8": -0.2}],
        generated_length=2,
    )
    request.add_event_generated_token(10)
    request.add_event_generated_token(8)
    request.generated_tokens.append(9)
    request.add_event_generated_token(9)
    record = DynamicInferenceRequestRecord.from_request(request)
    engine = types.SimpleNamespace(num_speculative_tokens=0)

    hit, pending_trim, prompt_score_trim = (
        DynamicInferenceEngine._check_stop_words_for_request_post_append(
            engine, request, record=record, num_new_tokens=1
        )
    )
    pending_log_probs = [-0.3][:-pending_trim] if pending_trim else [-0.3]
    pending_top_n = [{"9": -0.3}][:-pending_trim] if pending_trim else [{"9": -0.3}]
    request.generated_log_probs.extend(pending_log_probs)
    request.generated_top_n_logprobs.extend(pending_top_n)
    merged = record.merge()

    assert hit
    assert (pending_trim, prompt_score_trim) == (1, 0)
    assert merged.generated_tokens == [10]
    assert merged.generated_log_probs == [-0.1]
    assert merged.generated_top_n_logprobs == [{"10": -0.1}]
    assert merged.generated_length == 1
    assert _generated_event_tokens(merged) == merged.generated_tokens


@pytest.mark.parametrize("keep_stop", [False, True], ids=["strip", "keep"])
@pytest.mark.parametrize(
    "prompt_scores_already_stored", [False, True], ids=["pending-scores", "stored-scores"]
)
def test_stop_word_checkpoint_boundary_preserves_result_alignment(
    keep_stop, prompt_scores_already_stored
):
    """Stop matching and result metadata remain continuous across a checkpoint."""
    request = DynamicInferenceRequest(
        request_id=32,
        prompt_tokens=torch.tensor([1, 2, 3, 4]),
        sampling_params=SamplingParams(
            num_tokens_to_generate=8,
            return_log_probs=True,
            top_n_logprobs=1,
            skip_prompt_log_probs=False,
            detokenize_stop_sequence=keep_stop,
        ),
        stop_word_ids=[[8, 9]],
        generated_tokens=[10, 8],
        generated_log_probs=[-0.1, -0.2],
        generated_top_n_logprobs=[{"10": -0.1}, {"8": -0.2}],
        tpot=[0.01, 0.02],
    )
    request.add_event_generated_token(10)
    request.add_event_generated_token(8)
    record = DynamicInferenceRequestRecord.from_request(request)
    record.checkpoint()
    current = record[-1]
    prompt_log_probs = [-1.0, -1.1, -1.2, -1.3, -1.4]
    prompt_top_n = [{"p1": -1.0}, {"p2": -1.1}, {"p3": -1.2}, {"p4": -1.3}, {"p5": -1.4}]
    if prompt_scores_already_stored:
        current.prompt_log_probs = list(prompt_log_probs)
        current.prompt_top_n_logprobs = list(prompt_top_n)
    current.generated_tokens.extend([9, 99])
    current.tpot.extend([0.03, 0.04])
    current.add_event_generated_token(9)
    current.add_event_generated_token(99)
    original_current_prompt = current.prompt_tokens.clone()
    engine = types.SimpleNamespace(num_speculative_tokens=1)

    hit, pending_trim, prompt_score_trim = (
        DynamicInferenceEngine._check_stop_words_for_request_post_append(
            engine, current, record=record, num_new_tokens=2
        )
    )

    # A checkpoint prefill returns scores for its cumulative prompt followed
    # by the newly generated tokens. Apply the same tail trimming and split as
    # post_process_requests to validate both score classes.
    step_log_probs = ([] if prompt_scores_already_stored else prompt_log_probs) + [-0.3, -0.4]
    step_top_n = ([] if prompt_scores_already_stored else prompt_top_n) + [
        {"9": -0.3},
        {"99": -0.4},
    ]
    score_trim = pending_trim + prompt_score_trim
    if score_trim:
        step_log_probs = step_log_probs[:-score_trim]
        step_top_n = step_top_n[:-score_trim]
    if current.prompt_log_probs is None:
        current.prompt_log_probs = []
    if current.prompt_top_n_logprobs is None:
        current.prompt_top_n_logprobs = []
    prompt_score_count = len(current.prompt_tokens) - 1
    remaining_prompt_scores = max(0, prompt_score_count - len(current.prompt_log_probs))
    current.prompt_log_probs.extend(step_log_probs[:remaining_prompt_scores])
    current.generated_log_probs = step_log_probs[remaining_prompt_scores:]
    current.prompt_top_n_logprobs.extend(step_top_n[:remaining_prompt_scores])
    current.generated_top_n_logprobs = step_top_n[remaining_prompt_scores:]
    merged = record.merge()
    serialized = merged.serialize()

    assert hit
    if keep_stop:
        assert (pending_trim, prompt_score_trim) == (1, 0)
        assert torch.equal(current.prompt_tokens, original_current_prompt)
        assert current.remaining_prompt_tokens.tolist() == original_current_prompt.tolist()
        assert merged.generated_tokens == [10, 8, 9]
        assert merged.generated_log_probs == [-0.1, -0.2, -0.3]
        assert merged.generated_top_n_logprobs == [{"10": -0.1}, {"8": -0.2}, {"9": -0.3}]
    else:
        assert (pending_trim, prompt_score_trim) == (2, 0 if prompt_scores_already_stored else 1)
        assert current.prompt_tokens.tolist() == [1, 2, 3, 4, 10]
        assert current.remaining_prompt_tokens.tolist() == [1, 2, 3, 4, 10]
        assert merged.generated_tokens == [10]
        assert merged.generated_log_probs == [-0.1]
        assert merged.generated_top_n_logprobs == [{"10": -0.1}]

    assert len(merged.generated_log_probs) == len(merged.generated_tokens)
    assert len(merged.generated_top_n_logprobs) == len(merged.generated_tokens)
    assert len(merged.tpot) == len(merged.generated_tokens)
    assert _generated_event_tokens(merged) == merged.generated_tokens
    serialized_event_tokens = [
        event["payload"]["token_id"]
        for event in serialized["events"]
        if event["type"] == DynamicInferenceEventType.GENERATED_TOKEN.name
    ]
    assert serialized_event_tokens == merged.generated_tokens


@pytest.mark.parametrize("in_running_loop", [True, False], ids=["running-loop", "no-loop"])
def test_run_coroutine_sync_preserves_runtime_error(in_running_loop):
    engine = object.__new__(DynamicInferenceEngine)
    engine._loop = asyncio.new_event_loop()
    call_count = 0

    async def fail_from_engine():
        nonlocal call_count
        call_count += 1
        raise RuntimeError("original engine failure")

    async def call_inside_running_loop():
        engine._run_coroutine_sync(fail_from_engine())

    try:
        with pytest.raises(RuntimeError, match="original engine failure") as error:
            if in_running_loop:
                engine._loop.run_until_complete(call_inside_running_loop())
            else:
                engine._run_coroutine_sync(fail_from_engine())
    finally:
        engine._loop.close()
    assert call_count == 1
    if not in_running_loop:
        # The coroutine's error is not chained to the missing-loop probe.
        assert error.value.__context__ is None


# Fixed logits for the sampling tests: ids 0..9 carry 10 - 0.25 i (exact in bf16), all others -30.
_SAMPLING_LOGITS = [10.0 - 0.25 * i for i in range(10)]


def _sampling_support(temperature: float, top_k: int, top_p: float) -> set:
    """Token ids of the fp64 top-k-then-top-p distribution over the fixed sampling logits."""
    logits = torch.full((DynamicEngineTestConfig.vocab_size,), -30.0, dtype=torch.float64)
    logits[: len(_SAMPLING_LOGITS)] = torch.tensor(_SAMPLING_LOGITS, dtype=torch.float64)
    if temperature > 0:  # A greedy request (temperature 0) arrives as top_k=1: the argmax.
        logits /= temperature
    order = torch.argsort(logits, descending=True, stable=True)
    kept = order[:top_k] if top_k > 0 else order
    probs = torch.softmax(logits[kept], dim=-1)
    if 0.0 < top_p < 1.0:
        kept = kept[torch.cumsum(probs, 0) - probs <= top_p]
    return set(kept.tolist())


def _use_fixed_sampling_logits(env: DynamicEngineTestEnv) -> None:
    """Make the model return the fixed sampling logits for every token."""
    context = env.engine.context

    def forward(*args, **kwargs):
        tokens = kwargs.get("tokens", args[0] if args else kwargs.get("input_ids"))
        logits = torch.full(
            (*tokens.shape, env.config.vocab_size), -30.0, dtype=torch.bfloat16, device="cuda"
        )
        logits[..., : len(_SAMPLING_LOGITS)] = torch.tensor(
            _SAMPLING_LOGITS, dtype=torch.bfloat16, device="cuda"
        )
        if env.config.materialize_only_last_token_logits:
            logits = context.last_token_logits(logits).unsqueeze(0)
        return logits

    env.engine.controller.inference_wrapped_model.model.forward = forward


def _serve_requests(
    env: DynamicEngineTestEnv, prompts: List[List[int]], sampling_params: List[SamplingParams]
) -> Dict[int, DynamicInferenceRequest]:
    """Add one request per prompt and step the engine until all finish; return them by id."""
    for request_id, (prompt, params) in enumerate(zip(prompts, sampling_params)):
        env.engine._add_request(
            DynamicInferenceRequest(
                request_id=request_id,
                prompt_tokens=torch.tensor(prompt, dtype=torch.int64, device="cuda"),
                sampling_params=params,
            )
        )
    finished = {}
    for _ in range(200):
        if not env.engine.has_unfinished_requests():
            break
        for request in env.engine.step_modern()["finished_requests"]:
            finished[request.request_id] = request
    assert not env.engine.has_unfinished_requests()
    return finished


class KVHandoffTestMixin:
    """Helpers of the MoE KV-handoff witnesses, here and in test_dynamic_engine_single_rank.py."""

    @staticmethod
    def _handoff_config(**overrides):
        return DynamicEngineTestConfig(
            num_requests=1,
            min_prompt_length=70,
            max_prompt_length=70,
            num_tokens_to_generate=4,
            num_gap_steps=0,
            context_buffer_size_gb=0.02,
            context_block_size_tokens=64,
            context_max_requests=4,
            context_max_tokens=128,
            enable_prefix_caching=True,
            flash_attention_version=None,  # Newest installed FlashAttention: FA4 > FA3 > FA2.
            use_moe_layer_spec=True,
            transformer_impl="inference_optimized",
            top_k=1,
            **overrides,
        )

    @staticmethod
    def _run_to_completion(env):
        completed = []
        while env.engine.has_unfinished_requests():
            completed.extend(env.engine.step_modern()["finished_requests"])
        assert len(completed) == 1
        return completed[0]

    @staticmethod
    def _count_expert_forwards(env, counts, phase):
        for module in env.engine.controller.inference_wrapped_model.model.modules():
            if type(module).__name__ == "InferenceGroupedMLP":
                module.register_forward_hook(
                    lambda _module, _inputs, _output: counts.__setitem__(phase, counts[phase] + 1)
                )


class TestDynamicInferenceEngine(KVHandoffTestMixin, DynamicInferenceEngineTestBase):

    @classmethod
    def setup_class(cls):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            expert_model_parallel_size=1,
            expert_tensor_parallel_size=1,
        )

    @classmethod
    def teardown_class(cls):
        delete_cuda_graphs()
        reset_rounder()
        Utils.destroy_model_parallel()

    @pytest.mark.internal
    @pytest.mark.asyncio
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @_async_inference_mode
    async def test_real_coordinator_streams_before_completion_and_matches_greedy(self):
        """Cross real model steps, coordinator routing, and two independent clients."""
        config = DynamicEngineTestConfig(
            num_requests=0,
            min_prompt_length=513,
            max_prompt_length=514,
            num_tokens_to_generate=128,
            num_gap_steps=0,
            top_k=1,
            context_max_requests=4,
            context_max_tokens=256,
            context_block_size_tokens=256,
            enable_chunked_prefill=True,
            enable_prefix_caching=True,
        )
        env = self._build_test_env(config)
        env.engine.controller.tokenizer = _StreamingTransportTokenizer()

        async def generate(prompt, params):
            # Step on this loop: generate() would step on a helper thread, which starts on device 0.
            future = env.engine.add_request(int(next(env.engine.request_counter)), prompt, params)
            while not future.done():
                await env.engine.async_step()
            return future.result()

        shared_prefix = [3, 5, 7, 11] * 64
        prompts = [
            [*shared_prefix, *([13, 17, 19, 23] * 65)[:257]],
            [*shared_prefix, *([29, 31, 37, 41, 43] * 52)[:258]],
        ]
        baseline_params = [
            SamplingParams(
                num_tokens_to_generate=128,
                termination_id=-1,
                top_k=1,
                return_log_probs=True,
                top_n_logprobs=2,
                skip_prompt_log_probs=True,
                return_prompt_tokens=True,
            ),
            SamplingParams(
                num_tokens_to_generate=48, termination_id=-1, top_k=1, return_prompt_tokens=True
            ),
        ]
        baseline_tokens = []
        for prompt, params in zip(prompts, baseline_params, strict=True):
            completed = await generate(prompt, params)
            baseline_tokens.append(list(completed.generated_tokens))
        string_prompt = "serve"
        string_baseline = await generate(
            string_prompt,
            SamplingParams(
                num_tokens_to_generate=24, termination_id=-1, top_k=1, return_prompt_tokens=True
            ),
        )
        env.engine.reset()
        await generate(
            shared_prefix, SamplingParams(num_tokens_to_generate=1, termination_id=-1, top_k=1)
        )
        chunked_request_ids = []
        schedule_chunked_prefill = env.engine.schedule_chunked_prefill

        def observe_chunked_prefill():
            schedule_chunked_prefill()
            if env.engine.context.chunked_prefill_request_id >= 0:
                chunked_request_ids.append(env.engine.context.chunked_prefill_request_id)

        env.engine.schedule_chunked_prefill = observe_chunked_prefill
        # Send requests that share a prefix to the same engine at any data-parallel size.
        env.engine.context.prefix_caching_routing_alpha = 0.0

        coordinator_addr = await env.engine.start_listening_to_data_parallel_coordinator(
            hostname="127.0.0.1"
        )
        rank = torch.distributed.get_rank()
        clients = []
        primary_client = None
        rank_zero_error = None
        streamed_global_ids = set()
        try:
            if rank == 0:
                primary_client = InferenceClient(coordinator_addr)
                peer_client = InferenceClient(coordinator_addr)
                clients = [primary_client, peer_client]
                for client in clients:
                    client.start(loop=asyncio.get_running_loop(), connect_timeout_seconds=30)

                stream_params = [
                    SamplingParams(
                        num_tokens_to_generate=128,
                        termination_id=-1,
                        top_k=1,
                        return_log_probs=True,
                        top_n_logprobs=2,
                        skip_prompt_log_probs=True,
                        return_prompt_tokens=True,
                        streaming_interval=2,
                    ),
                    SamplingParams(
                        num_tokens_to_generate=48,
                        termination_id=-1,
                        top_k=1,
                        return_prompt_tokens=True,
                        streaming_interval=3,
                    ),
                ]
                streams = [
                    client.add_request_streaming(prompt, params)
                    for client, prompt, params in zip(clients, prompts, stream_params, strict=True)
                ]
                assert [stream.request_id for stream in streams] == [0, 0]

                async def collect(stream, expect_logprobs):
                    partials = []
                    final = None
                    first_partial_was_live = False
                    final_count = 0
                    async for item in stream:
                        if "partial" in item:
                            partial = item["partial"]
                            if not partials:
                                first_partial_was_live = not stream.finished
                            assert partial["new_tokens"]
                            if expect_logprobs:
                                assert len(partial["new_tokens"]) == len(partial["new_log_probs"])
                                assert len(partial["new_tokens"]) == len(
                                    partial["new_top_n_logprobs"]
                                )
                            else:
                                assert "new_log_probs" not in partial
                                assert "new_top_n_logprobs" not in partial
                            partials.append(partial)
                        else:
                            final_count += 1
                            final = item["final"]
                    assert first_partial_was_live
                    assert len(partials) >= 2
                    assert final_count == 1
                    assert final is not None
                    streamed_prefix = []
                    histories = []
                    for partial in partials:
                        streamed_prefix.extend(partial["new_tokens"])
                        histories.append(list(streamed_prefix))
                    final_tokens = list(final["generated_tokens"])
                    assert all(final_tokens[: len(history)] == history for history in histories)
                    return partials, final

                collected = await asyncio.wait_for(
                    asyncio.gather(collect(streams[0], True), collect(streams[1], False)),
                    timeout=120,
                )
                partials, finals = zip(*collected, strict=True)
                assert [list(final["generated_tokens"]) for final in finals] == baseline_tokens
                assert partials[0][0]["request_id"] != partials[1][0]["request_id"]
                for request_partials, final in zip(partials, finals, strict=True):
                    assert {partial["request_id"] for partial in request_partials} == {
                        final["request_id"]
                    }
                assert len(finals[0]["generated_log_probs"]) == len(finals[0]["generated_tokens"])
                assert len(finals[0]["generated_top_n_logprobs"]) == len(
                    finals[0]["generated_tokens"]
                )
                assert any(final["num_cached_tokens"] >= len(shared_prefix) for final in finals)
                streamed_global_ids = {
                    partial["request_id"]
                    for request_partials in partials
                    for partial in request_partials
                }
                for client in clients:
                    assert client.streams == {}
                    assert client.request_submission_times == {}

                class CurrentLoopBridge:
                    def __init__(self, loop) -> None:
                        self.loop = loop

                    async def run_async(self, coroutine):
                        return await coroutine

                    def run_sync(self, coroutine):
                        return asyncio.run_coroutine_threadsafe(coroutine, self.loop).result()

                def high_level(cls):
                    llm = cls.__new__(cls)
                    llm._is_primary_rank = True
                    llm._use_coordinator = True
                    llm._shutdown_called = False
                    llm._loop_manager = CurrentLoopBridge(asyncio.get_running_loop())
                    llm._coord_runtime = types.SimpleNamespace(client=primary_client)
                    return llm

                high_level_params = SamplingParams(
                    num_tokens_to_generate=24, termination_id=-1, top_k=1, return_prompt_tokens=True
                )
                async_result = await high_level(MegatronAsyncLLM).generate(
                    prompts[0], high_level_params
                )
                sync_llm = high_level(MegatronLLM)
                # The sync facade blocks while its bridge schedules on the client loop.
                [sync_result] = await asyncio.to_thread(
                    sync_llm.generate,
                    string_prompt,
                    SamplingParams(
                        num_tokens_to_generate=24,
                        termination_id=-1,
                        top_k=1,
                        return_prompt_tokens=True,
                    ),
                )
                assert list(async_result["generated_tokens"]) == baseline_tokens[0][:24]
                assert list(sync_result["generated_tokens"]) == list(
                    string_baseline.generated_tokens
                )

                cancelled_stream = primary_client.add_request_streaming(
                    prompts[1],
                    SamplingParams(
                        num_tokens_to_generate=128, termination_id=-1, top_k=1, streaming_interval=1
                    ),
                )
                survivor_stream = peer_client.add_request_streaming(
                    prompts[0],
                    SamplingParams(
                        num_tokens_to_generate=128, termination_id=-1, top_k=1, streaming_interval=2
                    ),
                )
                first_cancelled_item = await asyncio.wait_for(anext(cancelled_stream), timeout=30)
                assert "partial" in first_cancelled_item
                cancel_ack = primary_client.abort_request_and_wait(cancelled_stream.request_id)

                async def drain_cancelled():
                    with pytest.raises(InferenceRequestAborted):
                        async for _ in cancelled_stream:
                            pass

                cancel_results = await asyncio.wait_for(
                    asyncio.gather(cancel_ack, drain_cancelled(), collect(survivor_stream, False)),
                    timeout=120,
                )
                _, survivor_result = cancel_results[2]
                assert list(survivor_result["generated_tokens"]) == baseline_tokens[0]
                assert cancelled_stream.request_id not in primary_client.streams
                assert cancelled_stream.request_id not in primary_client.request_submission_times
                assert cancelled_stream.request_id not in primary_client._pending_source_requests
        except BaseException as error:
            rank_zero_error = error
        finally:
            if rank == 0 and primary_client is not None:
                primary_client.pause_engines()
            await asyncio.wait_for(env.engine.wait_until(EngineState.PAUSED), timeout=30)
            if rank == 0 and primary_client is not None:
                primary_client.stop_engines()
            await asyncio.wait_for(asyncio.shield(env.engine.engine_loop_task), timeout=30)
            if rank == 0 and primary_client is not None:
                for client in clients:
                    client.stop()
                process = env.engine.inference_coordinator_process
                process.join(timeout=10)
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=5)

        # With data parallelism the coordinator may route a request to any rank's engine.
        witnesses = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(
            witnesses,
            (
                env.engine.context.async_sched_step_count,
                env.engine._prefill_tokens_skipped,
                chunked_request_ids,
            ),
        )
        if rank_zero_error is not None:
            raise rank_zero_error
        if rank == 0:
            assert sum(witness[0] for witness in witnesses) > 0
            assert sum(witness[1] for witness in witnesses) >= len(shared_prefix)
            assert streamed_global_ids & set().union(*(witness[2] for witness in witnesses))

    @pytest.mark.internal
    @pytest.mark.skipif(
        int(os.environ.get("WORLD_SIZE", "1")) != 2,
        reason="the real KV handoff test requires exactly two distributed ranks",
    )
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize("kv_transport_backend", ["nccl", "nixl"])
    @torch.inference_mode()
    def test_real_kv_handoff_streams_imported_decode_and_matches_greedy(self, kv_transport_backend):
        """Transfer real prompt KV by push and pull backends, then stream decode."""
        if kv_transport_backend == "nixl" and not _HAVE_NIXL:
            pytest.skip("NIXL is not installed")
        rank = torch.distributed.get_rank()
        config = DynamicEngineTestConfig(
            num_requests=0,
            min_prompt_length=8,
            max_prompt_length=8,
            num_tokens_to_generate=6,
            max_sequence_length=24,
            top_k=1,
            enable_prefix_caching=True,
            kv_transport_backend=kv_transport_backend,
            context_block_size_tokens=256,
            context_max_requests=4,
            context_max_tokens=32,
        )
        prompt = [11, 12, 13, 14, 15, 16, 17, 18]

        baseline_env = self._build_test_env(config)
        baseline_params = SamplingParams(num_tokens_to_generate=6, termination_id=-1, top_k=1)
        baseline_future = baseline_env.engine.add_request(70, prompt, baseline_params)
        for _ in range(32):
            if baseline_future.done():
                break
            baseline_env.engine.step_modern()
        assert baseline_future.done()
        baseline_tokens = list(baseline_future.result().generated_tokens)
        del baseline_future, baseline_env
        gc.collect()
        torch.cuda.empty_cache()

        role = "prefill" if rank == 0 else "decode"
        env = self._build_test_env(config, engine_cls=StateHandoffDynamicInferenceEngine)
        engine = env.engine
        engine.setup_kv_transfer(role)
        if role == "decode":
            engine.use_coordinator = True
            engine.is_mp_coordinator = True
            engine.socket_for_receiving_requests = mock.MagicMock()

        decode_meta = [engine._kv_peer_metas if role == "decode" else None]
        torch.distributed.broadcast_object_list(decode_meta, src=1)

        handoff = [None]
        if role == "prefill":
            prefill_params = SamplingParams(
                num_tokens_to_generate=0,
                termination_id=-1,
                top_k=1,
                do_kv_handoff=True,
                skip_prompt_log_probs=True,
            )
            prefill_future = engine.add_request(71, prompt, prefill_params)
            for _ in range(32):
                if prefill_future.done():
                    break
                engine.step_modern()
            assert prefill_future.done()
            prefilled = prefill_future.result()
            assert prefilled.generated_tokens == []
            assert prefilled.disaggregated_params["kv_meta"]["resume_tokens"]
            handoff[0] = prefilled.disaggregated_params
        torch.distributed.broadcast_object_list(handoff, src=0)

        decode_future = None
        pending = None
        if role == "decode":
            # Match native KV_TRANSFER_READY -> SEND_KV ordering around the backend calls.
            if kv_transport_backend == "nccl":
                engine._notify_kv_transfer_ready = lambda _rid, _cached: (
                    torch.distributed.barrier()
                )
            stream_params = SamplingParams(
                num_tokens_to_generate=6,
                termination_id=-1,
                top_k=1,
                streaming=True,
                streaming_interval=1,
            )
            decode_future = engine.add_request_with_kv_handoff(
                71, prompt, stream_params, handoff[0]["kv_meta"], handoff[0]["block_ids"]
            )
            assert len(engine._pending_kv_imports) == 1
            pending = engine._pending_kv_imports[0]
            assert pending.handle is not None
        else:
            if kv_transport_backend == "nccl":
                # Both ranks enter the production backend concurrently (isend versus irecv).
                torch.distributed.barrier()
                engine.push_handoff_kv(71, [decode_meta[0]])
                assert engine.pending_kv_push_count == 1
        torch.distributed.barrier()

        if role == "prefill":
            if kv_transport_backend == "nccl":
                for _, handles in engine._pending_kv_pushes:
                    for handle in handles:
                        handle.wait()
        else:
            pending.handle.wait()
        torch.distributed.barrier()

        block_ids = handoff[0]["block_ids"] if role == "prefill" else pending.local_blocks
        transferred = engine.context.memory_buffer[:, :, block_ids].contiguous()
        block_digest = hashlib.sha256(
            transferred.view(torch.uint8).cpu().numpy().tobytes()
        ).hexdigest()
        digests = [None, None]
        torch.distributed.all_gather_object(digests, block_digest)
        assert digests[0] == digests[1]

        if role == "prefill":
            assert engine._poll_pending_kv_pushes() == int(kv_transport_backend == "nccl")
            engine.release_handoff_blocks(71)
            assert engine.pinned_handoff_block_count == 0
        else:
            assert engine._poll_pending_kv_imports() == 1
            assert engine._admit_pending_kv_imports() == 1
            assert not decode_future.done()
            assert engine.has_unfinished_requests()

            wire_calls = engine.socket_for_receiving_requests.send_multipart.call_args_list
            partial_frames = [
                call.args[0]
                for call in wire_calls
                if msgpack.unpackb(call.args[0][0], raw=False)[0]
                == Headers.ENGINE_REPLY_PARTIAL.value
            ]
            assert len(partial_frames) == 1
            imported_partial = msgpack.unpackb(partial_frames[0][1], raw=False)
            assert imported_partial["request_id"] == 71
            assert imported_partial["new_tokens"] == handoff[0]["kv_meta"]["resume_tokens"][:1]
            streamed_tokens = list(imported_partial["new_tokens"])
            sent_calls = len(wire_calls)

            for _ in range(32):
                if decode_future.done():
                    break
                engine.step_modern()
                calls = engine.socket_for_receiving_requests.send_multipart.call_args_list
                for call in calls[sent_calls:]:
                    frames = call.args[0]
                    if (
                        msgpack.unpackb(frames[0], raw=False)[0]
                        == Headers.ENGINE_REPLY_PARTIAL.value
                    ):
                        streamed_tokens.extend(msgpack.unpackb(frames[1], raw=False)["new_tokens"])
                sent_calls = len(calls)
            assert decode_future.done()

            engine._loop.run_until_complete(asyncio.sleep(0))
            decoded = decode_future.result()
            assert decoded.generated_tokens == baseline_tokens
            assert streamed_tokens == decoded.generated_tokens[: len(streamed_tokens)]
            assert streamed_tokens != decoded.generated_tokens
            final_frames = [
                call.args[0]
                for call in engine.socket_for_receiving_requests.send_multipart.call_args_list
                if msgpack.unpackb(call.args[0][0], raw=False)[0] == Headers.ENGINE_REPLY.value
            ]
            assert len(final_frames) == 1
            assert msgpack.unpackb(final_frames[0][1], raw=False)["request_id"] == 71
            assert not engine.requests
            assert not engine._pending_kv_imports

        torch.distributed.barrier()
        if kv_transport_backend == "nixl":
            engine._kv_transfer_agent.close()

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize("modality", ["image", "video"])
    @torch.inference_mode()
    def test_real_vlm_media_stream_matches_nonstreaming(self, modality):
        """Real vision and language forwards execute before live media-token partials."""
        config = DynamicEngineTestConfig(
            model_provider="vlm_encoder",
            num_requests=0,
            min_prompt_length=6,
            max_prompt_length=6,
            num_tokens_to_generate=8,
            max_sequence_length=32,
            top_k=1,
            context_max_requests=4,
            context_max_tokens=32,
        )
        env = self._build_test_env(config)
        engine = env.engine
        model = engine.controller.inference_wrapped_model.model
        prompt = [11, 98, 13]
        frame_count = 1 if modality == "image" else 2
        media = torch.linspace(
            -1, 1, frame_count * 4 * 3 * 14 * 14, dtype=torch.bfloat16, device="cuda"
        ).reshape(1, frame_count * 4, 3 * 14 * 14)
        media_kwargs = {
            "imgs": media,
            "imgs_sizes": torch.tensor([[28, 28]] * frame_count, dtype=torch.int32, device="cuda"),
        }
        if modality == "video":
            media_kwargs["num_frames"] = torch.tensor([frame_count], dtype=torch.int32)

        runtime = Counter()
        active_request = [None]

        def vision_forwarded(_module, _args, _output):
            runtime["vision-forwards"] += 1

        def language_forwarded(_module, _args, kwargs):
            runtime["language-forwards"] += 1
            request = active_request[0]
            decoder_input = kwargs.get("decoder_input")
            step_image_token_mask = engine.context.current_image_token_mask()
            if (
                request is None
                or decoder_input is None
                or decoder_input.shape[0] <= 1
                or step_image_token_mask is None
            ):
                return
            step_image_token_mask = step_image_token_mask[0]
            image_positions = step_image_token_mask >= 0
            if not image_positions.any():
                return
            image_indices = step_image_token_mask[image_positions]
            image_embeddings = request.image_embeddings.permute(1, 0, 2).reshape(
                -1, decoder_input.shape[-1]
            )
            runtime["vision-injections"] += int(
                torch.equal(decoder_input[:, 0][image_positions], image_embeddings[image_indices])
            )

        vision_hook = model.vision_model.register_forward_hook(vision_forwarded)
        language_hook = model.language_model.register_forward_pre_hook(
            language_forwarded, with_kwargs=True
        )

        def submit_and_drain(request_id, *, streaming, refit_epoch=None):
            params = SamplingParams(
                num_tokens_to_generate=8,
                termination_id=-1,
                top_k=1,
                streaming=streaming,
                streaming_interval=1,
                return_prompt_tokens=True,
            )
            future = engine.add_request(request_id, prompt, params, **media_kwargs)
            active_request[0] = engine.get_request(request_id)
            # Waiting images are encoded together before prefill; video is encoded on submission.
            assert (active_request[0].image_embeddings is None) == (modality == "image")
            partial_history = []
            first_partial_live = False
            refit_delivered = False
            sent = 0
            while not future.done():
                engine.step_modern()
                if not streaming:
                    continue
                calls = engine.socket_for_receiving_requests.send_multipart.call_args_list
                for call in calls[sent:]:
                    frames = call.args[0]
                    header, request_ids = msgpack.unpackb(frames[0], raw=False)
                    if header != Headers.ENGINE_REPLY_PARTIAL.value:
                        continue
                    assert request_ids == [request_id]
                    partial = msgpack.unpackb(frames[1], raw=False)
                    if not partial_history:
                        first_partial_live = not future.done() and engine.has_unfinished_requests()
                    partial_history.extend(partial["new_tokens"])
                    if refit_epoch is not None and not refit_delivered:
                        vision_forwards = runtime["vision-forwards"]
                        engine.socket_for_receiving_requests.recv_multipart.side_effect = [
                            [
                                msgpack.packb(
                                    [Headers.SET_GENERATION_EPOCH.value, refit_epoch],
                                    use_bin_type=True,
                                )
                            ],
                            dynamic_engine_coordinator.zmq.Again,
                        ]
                        assert engine.schedule_requests() == 1
                        assert runtime["vision-forwards"] == vision_forwards + 1
                        assert engine.get_request(request_id).policy_epoch[-1][1] == refit_epoch
                        refit_delivered = True
                sent = len(calls)
            assert refit_delivered is (refit_epoch is not None)
            return future.result(), partial_history, first_partial_live

        try:
            baseline, _, _ = submit_and_drain(0, streaming=False)
            engine.reset()
            engine.use_coordinator = True
            engine.is_mp_coordinator = True
            engine.socket_for_receiving_requests = mock.MagicMock()
            engine.model_parallel_publisher_socket = mock.MagicMock()
            streamed, history, first_partial_live = submit_and_drain(
                1, streaming=True, refit_epoch=7
            )

            assert runtime["vision-forwards"] == 3
            assert runtime["language-forwards"] > 0
            assert runtime["vision-injections"] == 2
            assert streamed.policy_epoch[-1][1] == 7
            assert first_partial_live
            assert history
            assert history == streamed.generated_tokens[: len(history)]
            assert history != streamed.generated_tokens
            assert streamed.generated_tokens == baseline.generated_tokens
            final_frames = [
                call.args[0]
                for call in engine.socket_for_receiving_requests.send_multipart.call_args_list
                if msgpack.unpackb(call.args[0][0], raw=False)[0] == Headers.ENGINE_REPLY.value
            ]
            assert len(final_frames) == 1
            assert msgpack.unpackb(final_frames[0][1], raw=False)["request_id"] == 1
        finally:
            vision_hook.remove()
            language_hook.remove()

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="paged handoff witness requires latest flash attn"
    )
    @torch.inference_mode()
    def test_moe_decode_after_nccl_kv_handoff_matches_uninterrupted_request(self):
        if not torch.distributed.is_initialized() or torch.distributed.get_world_size() != 2:
            pytest.skip("native NCCL handoff witness requires exactly two ranks")

        config = self._handoff_config(kv_transport_backend="nccl", hidden_size=256)

        baseline = self._build_test_env(config)
        baseline_request = baseline.requests[0]
        baseline_request.sampling_params.termination_id = -1
        baseline.engine._add_request(baseline_request)
        expected = self._run_to_completion(baseline).generated_tokens
        prompt = baseline_request.prompt_tokens.tolist()
        del baseline
        gc.collect()
        torch.cuda.empty_cache()
        rank = torch.distributed.get_rank()
        control_group = torch.distributed.new_group(backend="gloo")
        env = self._build_test_env(config, engine_cls=StateHandoffDynamicInferenceEngine)
        role = "prefill" if rank == 0 else "decode"
        env.engine.setup_kv_transfer(role)
        peer_metas = [None, None]
        torch.distributed.all_gather_object(
            peer_metas, env.engine._kv_transfer_agent.export_meta(), group=control_group
        )
        torch.distributed.barrier()  # Initialize the default NCCL communicator before P2P.
        expert_count = {"count": 0}
        self._count_expert_forwards(env, expert_count, "count")
        payload = [None]
        if rank == 0:
            request = env.requests[0]
            request.sampling_params.termination_id = -1
            request.sampling_params.do_kv_handoff = True
            request.sampling_params.num_tokens_to_generate = 0
            env.engine._add_request(request)
            prefill_result = self._run_to_completion(env)
            payload[0] = {
                "request_id": prefill_result.request_id,
                "block_ids": prefill_result.disaggregated_params["block_ids"],
                "kv_meta": prefill_result.disaggregated_params["kv_meta"],
            }
            assert env.engine.pinned_handoff_block_count == 2
        torch.distributed.broadcast_object_list(payload, src=0, group=control_group)
        handoff = payload[0]
        ready = torch.empty(1, dtype=torch.int32)
        if rank == 1:
            env.engine._notify_kv_transfer_ready = lambda *_: torch.distributed.send(
                ready, 0, group=control_group
            )
        future = None
        if rank == 1:
            future = env.engine.add_request_with_kv_handoff(
                handoff["request_id"],
                prompt,
                SamplingParams(num_tokens_to_generate=4, termination_id=-1, top_k=1),
                handoff["kv_meta"],
                handoff["block_ids"],
            )
            assert env.engine.pending_kv_import_count == 1
        if rank == 0:
            torch.distributed.recv(ready, 1, group=control_group)
            env.engine.push_handoff_kv(handoff["request_id"], [peer_metas[1]])
            assert env.engine.pending_kv_push_count == 1
            for handle in env.engine._pending_kv_pushes[0][1]:
                handle.wait()
            assert env.engine._poll_pending_kv_pushes() == 1
            env.engine.release_handoff_blocks(handoff["request_id"])
            assert env.engine.pinned_handoff_block_count == 0
            decoded_tokens = None
        else:
            env.engine._pending_kv_imports[0].handle.wait()
            assert env.engine._poll_pending_kv_imports() == 1
            assert env.engine._admit_pending_kv_imports() == 1
            assert env.engine.context.num_prefill_requests == 0
            decoded = self._run_to_completion(env)
            decoded_tokens = decoded.generated_tokens
            assert future.done() and future.result().generated_tokens == expected
            assert env.engine.pending_kv_import_count == 0
            assert env.engine.context.total_request_count == 0
        receipts = [None, None]
        torch.distributed.all_gather_object(
            receipts,
            {"role": role, "experts": expert_count["count"], "tokens": decoded_tokens},
            group=control_group,
        )
        assert receipts[0]["role"] == "prefill" and receipts[0]["experts"] > 0
        assert receipts[1]["role"] == "decode" and receipts[1]["experts"] > 0
        assert receipts[1]["tokens"] == expected
        torch.distributed.destroy_process_group(control_group)

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    def test_add_request_from_host_tokens_does_not_synchronize(self) -> None:
        """Adding a request from host token IDs does not wait for the GPU, and the
        request still generates normally."""
        block_size = 64
        test_config = DynamicEngineTestConfig(
            model_provider="gpt",
            num_requests=0,
            num_tokens_to_generate=4,
            context_max_tokens=512,
            context_max_requests=4,
            context_block_size_tokens=block_size,
            max_sequence_length=512,
            enable_prefix_caching=True,
            use_cuda_graphs_for_non_decode_steps=False,
        )
        env = self._build_test_env(test_config)
        model = env.engine.controller.inference_wrapped_model.model
        model.forward = partial(mock_forward, vocab_size=test_config.vocab_size)
        prompt = [token % 90 + 1 for token in range(3 * block_size + 5)]

        previous = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            env.engine.add_request(
                0, prompt, SamplingParams(num_tokens_to_generate=4, termination_id=-1)
            )
        finally:
            torch.cuda.set_sync_debug_mode(previous)

        request = env.engine.get_request(0)
        assert request.prompt_tokens.is_cuda
        assert request.prompt_tokens.tolist() == prompt
        assert request.precomputed_block_hashes == compute_block_hashes_batched(
            torch.tensor(prompt), block_size=block_size
        )
        while env.engine.has_unfinished_requests():
            env.engine.step_modern()
        assert len(request.generated_tokens) == 4

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize("model_provider", ["gpt", "hybrid"])
    @pytest.mark.parametrize("num_cuda_graphs", [None, 1, 4, -1])
    @pytest.mark.parametrize(
        "inference_cuda_graph_scope", [InferenceCudaGraphScope.layer, InferenceCudaGraphScope.block]
    )
    def test_simple(self, model_provider, num_cuda_graphs, inference_cuda_graph_scope) -> None:
        """Simple test that runs without errors, and validates output."""
        skip_if_mamba_sequence_packing_not_available(model_provider)
        num_tokens_to_generate = 16

        # Run test.
        # Force decode-only CG capture: capturing mixed graphs across the full range will OOM.
        env = self._run_test(
            num_tokens_to_generate=num_tokens_to_generate,
            model_provider=model_provider,
            num_cuda_graphs=num_cuda_graphs,
            inference_cuda_graph_scope=inference_cuda_graph_scope,
            force_build_cuda_graphs=True,
            context_max_requests=128,
            use_cuda_graphs_for_non_decode_steps=False,
        )

        # Validate max_requests, max_tokens.
        assert env.engine.context.max_tokens == DynamicInferenceContext.DEFAULT_MAX_TOKENS

        if num_cuda_graphs is not None:
            assert env.engine.context.cuda_graph_token_counts is not None
            assert env.engine.context.cuda_graph_batch_dimensions_list
            model = env.engine.controller.inference_wrapped_model.model
            if inference_cuda_graph_scope == InferenceCudaGraphScope.block:
                # GPT and hybrid models both own the block-scope graph at model level;
                # GPT removes the decoder's fallback manager at construction.
                assert model.cudagraph_manager.cudagraph_runners
                assert not hasattr(model.decoder, 'cudagraph_manager')
            else:
                # check if cudagraph runners are created at the layer level
                for layer in model.decoder.layers:
                    assert layer.cudagraph_manager.cudagraph_runners

        # Because the TextGenerationController produces different outputs on different DP ranks,
        # only verify the accuracy of the output on DP rank 0.
        if parallel_state.get_data_parallel_rank() == 0:

            # Validate generated tokens.
            gpt_expected_generated_tokens = [
                [69, 85, 55, 74, 56, 89, 64, 59, 55, 67, 15, 58, 6, 37, 54, 47],
                [29, 54, 33, 72, 45, 76, 41, 56, 28, 25, 17, 2, 61, 6, 98, 76],
                [35, 78, 54, 16, 79, 98, 22, 5, 60, 0, 1, 76, 77, 11, 25, 7],
                [25, 75, 57, 85, 81, 37, 88, 17, 71, 15, 70, 64, 50, 0, 64, 45],
                [32, 5, 85, 75, 30, 68, 23, 33, 20, 26, 89, 20, 49, 28, 38, 81],
                [33, 69, 32, 49, 93, 24, 33, 6, 54, 89, 92, 97, 42, 80, 50, 53],
                [82, 78, 78, 65, 26, 5, 69, 36, 37, 99],
                [51, 70, 22, 1, 87, 42, 36, 26, 27, 56, 82, 32, 8, 80, 20, 43],
            ]

            # Request 4's 11th token is a near-tie of the exponential-race sampler under the
            # fp32 head (on GB300: 73 at p/q 0.86136 against 35 at 0.86035, a relative margin
            # of 1.2e-3; every other race of the run has a margin of 9e-3 or more), and the
            # GPU classes land on different sides of it: Hopper (the dgx_h100 CI) samples 35,
            # Blackwell 73. Keyed by the compute capability, as the repository keys its other
            # platform-dependent expectations.
            hybrid_near_tie_token = 73 if torch.cuda.get_device_capability()[0] >= 10 else 35
            mamba_expected_generated_tokens = [
                [69, 85, 55, 74, 85, 89, 64, 59, 55, 67, 15, 58, 6, 37, 34, 47],
                [29, 16, 33, 30, 45, 76, 41, 46, 82, 17, 17, 2, 61, 6, 98, 76],
                [35, 78, 54, 16, 79, 98, 22, 5, 37, 30, 1, 76, 5, 11, 25, 86],
                [25, 75, 57, 85, 81, 59, 88, 38, 71, 15, 70, 64, 50, 0, 64, 45],
                [32, 5, 85, 75, 30, 68, 23, 33, 20, 26, hybrid_near_tie_token, 20, 49, 28, 34, 81],
                [87, 69, 32, 49, 93, 24, 33, 6, 54, 89, 92, 97, 42, 80, 50, 53],
                [82, 78, 78, 19, 70, 5, 97, 36, 37, 99],
                [51, 70, 22, 1, 87, 42, 36, 26, 27, 56, 82, 32, 8, 20, 20, 43],
            ]

            if model_provider == "gpt":
                expected_generated_tokens_list = gpt_expected_generated_tokens
            elif model_provider == "hybrid":
                expected_generated_tokens_list = mamba_expected_generated_tokens
            else:
                raise ValueError(f"Invalid model_provider {model_provider}")

            print(f"Validating {len(env.requests)} requests.")
            print(f"Expected generated tokens: {expected_generated_tokens_list}")
            print(
                f"Actual generated tokens: {[request.generated_tokens for request in env.requests]}"
            )

            assert len(env.requests) == len(expected_generated_tokens_list)

            for request, expected_generated_tokens in zip(
                env.requests, expected_generated_tokens_list
            ):
                assert request.generated_tokens == expected_generated_tokens, (
                    f"request {request.request_id}, "
                    f"result ({request.generated_tokens}) != "
                    f"expected ({expected_generated_tokens})."
                )

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize("kv_cache_management_mode", ["persist", "recompute"])
    @torch.inference_mode()
    def test_start_suspended(self, kv_cache_management_mode: str) -> None:
        """The first resume() captures and enters gc_mode; later cycles follow the normal rule."""
        try:
            env = self._run_test(
                num_tokens_to_generate=16,
                num_cuda_graphs=1,
                force_build_cuda_graphs=True,
                context_max_requests=128,
                use_cuda_graphs_for_non_decode_steps=False,
                kv_cache_management_mode=kv_cache_management_mode,
                static_kv_memory_pointers=(kv_cache_management_mode == "persist"),
                start_suspended=True,
                gc_mode="defer_full",
            )
            first_capture = env.engine.capture_stats
            assert first_capture is not None
            for request in env.requests:
                assert request.status == Status.COMPLETED

            # Later cycles follow the normal rule: PERSIST keeps the graphs, RECOMPUTE recaptures.
            env.engine.suspend()
            assert not DeferredFullGC.is_active()
            env.engine.resume()
            assert DeferredFullGC.is_active()
            kept = env.engine.capture_stats is first_capture
            assert kept == (kv_cache_management_mode == "persist")
        finally:
            DeferredFullGC.unset_active()

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    def test_full_iteration_impl_does_not_setup_inference_cuda_graphs(self) -> None:
        """impl=full_iteration is training-only; inference graph setup follows inference scope."""
        env = self._build_test_env(
            DynamicEngineTestConfig(
                model_provider="gpt",
                num_tokens_to_generate=4,
                num_cuda_graphs=1,
                force_build_cuda_graphs=True,
                context_max_requests=128,
                cuda_graph_impl="full_iteration",
                inference_cuda_graph_scope=InferenceCudaGraphScope.none,
            )
        )

        self._assert_inference_cuda_graphs_disabled(env)

        with mock.patch.object(
            env.engine.controller,
            "_dynamic_step_forward_logits",
            wraps=env.engine.controller._dynamic_step_forward_logits,
        ) as forward_logits:
            with torch.inference_mode():
                env.engine.create_cuda_graphs()

        assert forward_logits.call_count == 0

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    def test_deprecated_full_iteration_inference_scope_matches_new_flag_runtime_behavior(
        self,
    ) -> None:
        """Deprecated scope='full_iteration_inference' must still build block-level graphs."""
        with pytest.warns(
            DeprecationWarning, match="cuda_graph_modules 'full_iteration_inference' is deprecated"
        ):
            env = self._run_test(
                num_tokens_to_generate=4,
                model_provider="gpt",
                num_cuda_graphs=1,
                cuda_graph_modules='full_iteration_inference',
                force_build_cuda_graphs=True,
                context_max_requests=128,
            )

        model = env.engine.controller.inference_wrapped_model.model
        assert model.config.inference_cuda_graph_scope == InferenceCudaGraphScope.block
        assert model.config.cuda_graph_modules == []
        assert model.cudagraph_manager.cudagraph_runners
        assert not hasattr(model.decoder, 'cudagraph_manager')
        for layer in model.decoder.layers:
            assert not hasattr(layer, 'cudagraph_manager')

    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    def test_token_overflow_transient(self) -> None:
        """Test token overflow."""
        test_config = DynamicEngineTestConfig(
            num_requests=2,
            min_prompt_length=512,
            max_prompt_length=512,
            num_tokens_to_generate=2,
            context_max_tokens=900,
        )
        env = self._build_test_env(test_config)
        env.engine._add_request(env.requests[0])
        env.engine._add_request(env.requests[1])
        env.engine.schedule_waiting_requests()
        assert list(env.engine.waiting_request_ids) == [1]

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.skip(
        reason="activate for `megatron-core >= 0.16`, after fixing "
        "`raise TokenOverflowError(is_transient=False)` compatibility with "
        "legacy tests."
    )
    def test_token_overflow_nontransient(self) -> None:
        """Test token overflow (non-transient)."""
        test_config = DynamicEngineTestConfig(context_max_tokens=8)
        env = self._build_test_env(test_config)
        try:
            env.engine._add_request(env.requests[0])
        except TokenOverflowError as e:
            assert e.is_transient == False
        else:
            raise Exception("should have raised TokenOverflowError(is_transient=False).")

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize("model_provider", ["gpt", "hybrid"])
    def test_block_overflow(self, model_provider: str) -> None:
        """Test block overflow."""
        skip_if_mamba_sequence_packing_not_available(model_provider)
        env = self._build_test_env(DynamicEngineTestConfig(model_provider=model_provider))
        context = env.engine.context
        block_size_bytes = context.block_size_bytes
        buffer_size_gb = (block_size_bytes + 1) / 1024**3
        test_config = DynamicEngineTestConfig(
            context_buffer_size_gb=buffer_size_gb, model_provider=model_provider
        )
        env = self._build_test_env(test_config)
        env.engine._add_request(env.requests[0])
        assert list(env.engine.waiting_request_ids) == [0]

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    def test_block_overflow_insufficient_kv_cache(self) -> None:
        """Test that a request fails when KV cache blocks cannot fit the request's sequence."""
        # Use a large max_sequence_length with a small buffer so that the total
        # block count is smaller than what a single max-length request needs.
        # With num_tokens_total=8192 and prompt_length=4, the request needs
        # ceil(8192 / 256) = 32 blocks, but the small buffer only has ~8 blocks.
        test_config = DynamicEngineTestConfig(
            num_requests=1,
            min_prompt_length=4,
            max_prompt_length=4,
            num_tokens_to_generate=None,
            num_tokens_total=8192,
            max_sequence_length=8192,
            context_buffer_size_gb=0.001,
            context_block_size_tokens=256,
            context_max_tokens=16384,
        )
        env = self._build_test_env(test_config)
        request = env.requests[0]
        env.engine._add_request(request)
        assert request.status == Status.FAILED
        assert list(env.engine.waiting_request_ids) == []

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    def test_max_sequence_length_clamp(self) -> None:
        """Clamp (not reject) when num_tokens_to_generate exceeds the remaining sequence budget."""
        test_config = DynamicEngineTestConfig(
            num_requests=1, min_prompt_length=8, max_prompt_length=8, num_tokens_to_generate=4
        )
        env = self._build_test_env(test_config)
        request = env.requests[0]

        remaining_tokens = env.engine.context.max_sequence_length - len(request.prompt_tokens)
        request.sampling_params.num_tokens_to_generate = remaining_tokens + 100

        env.engine._add_request(request)

        # Clamped to the remaining budget, not rejected.
        assert request.status != Status.FAILED
        assert request.sampling_params.num_tokens_to_generate == remaining_tokens

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    @pytest.mark.parametrize("num_speculative_tokens,exact_fit_tokens", [(0, 249), (2, 247)])
    def test_generation_within_tight_kv_pool(
        self, num_speculative_tokens: int, exact_fit_tokens: int
    ) -> None:
        """Admission is bounded by what the shared pool can grant a running request.
        Only stored tokens need slots:
        the final sampled token is never stored, the last decode step stores its speculative drafts.
        Exact fit: 8 prompt + (exact_fit_tokens - 1) outputs + drafts = 256."""
        env = self._build_test_env(DynamicEngineTestConfig())
        block_size_bytes = env.engine.context.block_size_bytes

        # 2-block pool: 1 usable + 1 dummy.
        test_config = DynamicEngineTestConfig(
            num_requests=3,
            min_prompt_length=8,
            max_prompt_length=8,
            num_tokens_to_generate=None,
            max_sequence_length=512,
            num_speculative_tokens=num_speculative_tokens,
            context_buffer_size_gb=2 * block_size_bytes / 1024**3,
            context_paused_buffer_size_gb=0.0,
            context_max_requests=4,
        )
        env = self._build_test_env(test_config)

        # The msl-derived default budget (8 + 504) exceeds the usable block.
        doomed_request = env.requests[0]
        env.engine._add_request(doomed_request)
        assert doomed_request.status == Status.FAILED

        # One more stored token than the usable block holds; fails at admission.
        overflow_request = env.requests[2]
        overflow_request.sampling_params.num_tokens_to_generate = exact_fit_tokens + 1
        env.engine._add_request(overflow_request)
        assert overflow_request.status == Status.FAILED

        # An exact-fit request runs to completion.
        request = env.requests[1]
        request.sampling_params.num_tokens_to_generate = exact_fit_tokens
        request.sampling_params.termination_id = -1  # never terminate early
        env.engine._add_request(request)
        assert request.status != Status.FAILED

        # Bound the loop so a scheduling regression fails instead of hanging.
        for _ in range(400):
            self._run_step(env)
            if not env.engine.has_unfinished_requests():
                break
        assert not env.engine.has_unfinished_requests()
        assert request.status == Status.COMPLETED
        assert len(request.output) == exact_fit_tokens

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    def test_sustained_kv_cache_saturation_with_paused_retention(self) -> None:
        """Many concurrent requests against a KV pool far too small to hold them all.

        The other eviction tests pin the paused buffer to zero, so every pause turns
        into an immediate eviction and the retention budget is never consulted. Here
        the budget holds two blocks, which is smaller than the number of requests that
        pause, so `update_requests` has to retain some paused requests, resume others,
        and evict only the overflow -- repeatedly, over many steps.

        This is the shape high-concurrency RL workloads hit and standalone inference
        tests do not: the invariants worth pinning are that the retention budget is
        never exceeded, that requeued requests still generate their full output, and
        that the pool drains completely afterwards. A block leaked during a saturation
        storm silently shrinks capacity for every later request.
        """
        num_requests = 16
        prompt_length = 256
        num_tokens_to_generate = 64
        block_size_tokens = 256
        pool_block_count = 8
        paused_block_count = 2

        probe_env = self._build_test_env(DynamicEngineTestConfig())
        block_size_bytes = probe_env.engine.context.block_size_bytes

        # A prompt fills exactly one block, so every request needs a second block on
        # its first decode step -- the pause trigger. Sizing in whole blocks (+1 byte
        # to survive the float GB round trip) keeps the pool arithmetic exact.
        test_config = DynamicEngineTestConfig(
            num_requests=num_requests,
            min_prompt_length=prompt_length,
            max_prompt_length=prompt_length,
            num_tokens_to_generate=num_tokens_to_generate,
            context_block_size_tokens=block_size_tokens,
            context_buffer_size_gb=(pool_block_count * block_size_bytes + 1) / 1024**3,
            context_paused_buffer_size_gb=(paused_block_count * block_size_bytes + 1) / 1024**3,
            context_max_requests=num_requests,
            model_provider="gpt",
        )
        env = self._build_test_env(test_config)
        context = env.engine.context
        allocator = context.kv_block_allocator

        # Fail loudly if the buffer sizing did not land where the test assumes, rather
        # than silently running a differently-shaped workload.
        assert allocator.pool_size == pool_block_count
        assert allocator.paused_limit == paused_block_count

        # Deterministic logits: random weights make torch.multinomial trip over NaNs.
        vocab_size = test_config.vocab_size

        def mock_greedy_forward(*args, **kwargs):
            tokens = kwargs.get("tokens", args[0] if args else kwargs.get("input_ids"))
            logits = torch.zeros(
                *tokens.shape, vocab_size, device=tokens.device, dtype=torch.bfloat16
            )
            logits[:, :, 0] = 100.0
            if test_config.materialize_only_last_token_logits:
                logits = context.last_token_logits(logits).unsqueeze(0)
            return logits

        env.engine.controller.inference_wrapped_model.model.forward = mock_greedy_forward

        # Every request arrives up front, so the engine has to queue and reschedule
        # rather than admitting them at a comfortable rate.
        for request in env.requests:
            request.sampling_params.termination_id = -1  # run the full output length
            env.engine._add_request(request)

        finished_requests = []
        max_paused_block_count = 0

        # Drive admission through step_modern so async scheduling only mutates the
        # request rows after consuming the pending forward. Bound the loop so a
        # scheduling regression fails instead of hanging.
        for _ in range(4000):
            if not env.engine.has_unfinished_requests():
                break
            finished_requests.extend(env.engine.step_modern()["finished_requests"])

            # Checked at a step boundary, i.e. after the pause/resume/evict lifecycle
            # has settled: paused requests may only retain blocks within the budget.
            paused_block_count_now = allocator.get_paused_used()
            assert paused_block_count_now <= allocator.paused_limit
            max_paused_block_count = max(max_paused_block_count, paused_block_count_now)

        assert not env.engine.has_unfinished_requests()

        # The workload has to have actually saturated the cache, otherwise the
        # assertions above are vacuous and the test rots into a no-op. A request
        # surviving a step boundary while paused is what a zero budget cannot
        # produce -- with no retention every paused request must resume or be
        # evicted immediately -- so together with an eviction this pins the
        # partial-retention path the other tests skip.
        assert max_paused_block_count > 0, "no request was ever retained paused"
        assert env.engine.evicted_request_count > 0, "no request overflowed the budget"

        # Requeued requests resume from a checkpointed prompt, so the output length is
        # what catches a token double-counted or dropped across an eviction.
        assert len(finished_requests) == num_requests
        for request in finished_requests:
            assert request.status == Status.COMPLETED, f"request {request.request_id} unfinished"
            assert len(request.generated_tokens) == num_tokens_to_generate

        # No block, request row, or token slot may survive the storm.
        assert allocator.get_total_used() == 0
        assert allocator.pool_avail == allocator.pool_size - 1
        assert context.total_request_count == 0
        assert context.paused_request_count == 0

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    def test_paused_requests_behind_stalled_chunked_prefill_make_progress(self) -> None:
        """Decode requests paused behind a chunked prefill that has taken the rest of the pool.

        See `run_paused_behind_stalled_chunked_prefill`; the expert-parallel variant is in
        test_dynamic_engine_parallel_and_chunked_prefill.py.
        """
        run_paused_behind_stalled_chunked_prefill(self, mock_forward=True)

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    def test_streaming_partials_match_merged_record_after_eviction(self) -> None:
        """Streamed token/logprob deltas equal `record.merge()` for evicted requests.

        A KV pool too small for all requests with no paused-block budget forces
        evictions. An evicted request resumes as a new record segment whose
        `generated_tokens` restart at 0, while its stream offset is already
        non-zero; the stream must continue from the merged position instead of
        skipping (or stalling on) tokens generated after the resume.
        """
        num_requests = 8
        prompt_length = 256
        num_tokens_to_generate = 48
        block_size_tokens = 256
        pool_block_count = 6

        probe_env = self._build_test_env(DynamicEngineTestConfig())
        block_size_bytes = probe_env.engine.context.block_size_bytes

        test_config = DynamicEngineTestConfig(
            num_requests=num_requests,
            min_prompt_length=prompt_length,
            max_prompt_length=prompt_length,
            num_tokens_to_generate=num_tokens_to_generate,
            context_block_size_tokens=block_size_tokens,
            context_buffer_size_gb=(pool_block_count * block_size_bytes + 1) / 1024**3,
            context_paused_buffer_size_gb=0.0,
            context_max_requests=num_requests,
            return_log_probs=True,
            skip_prompt_log_probs=True,
            model_provider="gpt",
        )
        env = self._build_test_env(test_config)
        engine = env.engine
        context = engine.context
        vocab_size = test_config.vocab_size

        # Deterministic, position-dependent tokens (next = input + 1) so a skipped
        # or repeated token changes the streamed sequence, not just its length.
        def mock_increment_forward(*args, **kwargs):
            tokens = kwargs.get("tokens", args[0] if args else kwargs.get("input_ids"))
            logits = torch.zeros(
                *tokens.shape, vocab_size, device=tokens.device, dtype=torch.bfloat16
            )
            next_tokens = (tokens + 1) % (vocab_size - 1)
            logits.scatter_(-1, next_tokens.unsqueeze(-1), 100.0)
            if test_config.materialize_only_last_token_logits:
                logits = context.last_token_logits(logits).unsqueeze(0)
            return logits

        engine.controller.inference_wrapped_model.model.forward = mock_increment_forward

        for request in env.requests:
            request.sampling_params.termination_id = -1
            request.sampling_params.streaming = True
            engine._add_request(request)

        # Mirror the coordinator branch of `async_bookkeep`: drop finished
        # requests' offsets, then stream deltas for the remaining requests.
        engine._partial_emit_lengths = {}
        engine.socket_for_receiving_requests = mock.Mock()
        streamed = {}
        segments_seen = {}
        finished_requests = []
        for _ in range(4000):
            if not engine.has_unfinished_requests():
                break
            step_finished = engine.step_modern()["finished_requests"]
            finished_requests.extend(step_finished)
            for request in step_finished:
                engine._partial_emit_lengths.pop(request.request_id, None)
            for rid, entry in engine.requests.items():
                segments_seen[rid] = max(segments_seen.get(rid, 1), len(entry.record.requests))
            _collect_streamed_partials(engine, streamed)

        assert not engine.has_unfinished_requests()
        assert engine.evicted_request_count > 0, "no request was evicted"
        assert len(finished_requests) == num_requests

        resumed_and_streamed = 0
        for request in finished_requests:
            assert len(request.generated_tokens) == num_tokens_to_generate
            out = streamed.get(request.request_id, {"tokens": [], "log_probs": []})
            sent = len(out["tokens"])
            assert out["tokens"] == request.generated_tokens[:sent], request.request_id
            assert out["log_probs"] == request.generated_log_probs[:sent], request.request_id
            # Only the final step's token(s) may be left to the final reply.
            assert sent >= num_tokens_to_generate - 1, (request.request_id, sent)
            if segments_seen.get(request.request_id, 1) > 1:
                resumed_and_streamed += 1
        assert resumed_and_streamed > 0, "no evicted request streamed after resuming"
        assert context.active_token_count == 0

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    def test_cuda_graph_padding_uses_dummy_block(self) -> None:
        """One real request in a four-request graph bucket: the padded block-table
        rows must hold the dummy block index, not the old -1 sentinel (OOB reads)."""
        test_config = DynamicEngineTestConfig(
            num_requests=1,
            min_prompt_length=8,
            max_prompt_length=8,
            num_cuda_graphs=1,
            context_max_requests=4,
        )
        env = self._build_test_env(test_config)
        context = env.engine.context

        env.engine._add_request(env.requests[0])
        self._run_step(env)  # prefill
        self._run_step(env)  # decode: 1 real request in the 4-request graph bucket

        assert context.using_cuda_graph_this_step()
        assert context.padded_batch_dimensions.req_count == 4
        padded_rows = context._cpu_mha_block_table[1:4]
        assert (padded_rows != -1).all()
        assert (padded_rows == context.kv_block_allocator.dummy_block_idx).all()

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    def test_active_row_block_table_tail_uses_dummy_block(self) -> None:
        """A real request's unallocated trailing block-table columns must be
        staged as the dummy block, not the -1 sentinel: graphed decode
        advertises max_seqlen_k = max_sequence_length, so the kernel's
        page-table reach can include the tail of a near-limit request."""
        test_config = DynamicEngineTestConfig(
            num_requests=1,
            min_prompt_length=8,
            max_prompt_length=8,
            num_cuda_graphs=1,
            context_max_requests=4,
            max_sequence_length=512,
        )
        env = self._build_test_env(test_config)
        context = env.engine.context

        env.engine._add_request(env.requests[0])
        self._run_step(env)  # prefill
        self._run_step(env)  # decode: graphed, one real row

        assert context.using_cuda_graph_this_step()
        # The 512-token budget spans two 256-token pages. 8-token prompt allocates only the first.
        # So the real row genuinely has an unallocated tail to pin.
        block_count = int(context.request_kv_block_counts[0].item())
        staged_row = context._cpu_mha_block_table[0]
        assert 0 < block_count < staged_row.numel()
        assert (staged_row != -1).all()
        assert (staged_row[block_count:] == context.kv_block_allocator.dummy_block_idx).all()

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize("model_provider", ["gpt", "hybrid"])
    def test_multi_add(self, model_provider: str) -> None:
        """Test adding multiple requests simultaneously."""
        skip_if_mamba_sequence_packing_not_available(model_provider)
        self._run_test(num_gap_steps=0, model_provider=model_provider)

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize(
        # Cover three regimes:
        #   - SWA active on every layer (window_attn_skip_freq=None)
        #   - SWA active on a subset of layers (gpt-oss style: every other layer)
        #   - window smaller than the longest sequence we generate, so the
        #     kernel actually applies the local-attention mask.
        "window_size,window_attn_skip_freq",
        [((4, 0), None), ((4, 0), 2), ((127, 0), 2)],
    )
    def test_sliding_window_attention(
        self, window_size: Tuple[int, int], window_attn_skip_freq: Optional[int]
    ) -> None:
        """Exercise SWA on the dynamic batching (FA2/FA3/FA4) attention path.

        This mirrors the gpt-oss configuration (window 127 to the left, no
        future tokens, applied every other layer) at a much smaller scale.
        The test only checks that decoding runs end-to-end and produces the
        expected number of tokens; numerical correctness of the SWA kernels
        themselves is owned by the upstream flash-attention test suites.
        """
        self._run_test(
            model_provider="gpt",
            num_gap_steps=0,
            window_size=window_size,
            window_attn_skip_freq=window_attn_skip_freq,
            # Disable CUDA graphs: this test only validates the SWA plumbing
            # through the attention kernel, not the CG capture path.
            num_cuda_graphs=None,
        )

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize("model_provider", ["gpt", "hybrid"])
    def test_fixed_output_lengths(self, model_provider: str) -> None:
        """Test generating a fixed number of output tokens."""
        skip_if_mamba_sequence_packing_not_available(model_provider)
        self._run_test(use_fixed_output_lengths=True, model_provider=model_provider)

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize("use_non_decode", [False, True])
    def test_cuda_graph_token_counts(self, use_non_decode: bool) -> None:
        """Test initialization of `cuda_graph_token_counts` in dynamic context."""

        # Exponential-decay graph distribution (halve from max down to tp_size). Pinned
        # explicitly below: the production default is HYBRID, which spaces the
        # decode-only family linearly instead and so yields different token counts.
        # decode-only path: cuda_graph_max_tokens = max_requests * (spec+1) = 80.
        # non-decode path: cuda_graph_max_tokens = self.max_tokens (DEFAULT 16384);
        # most large prefill sizes are filtered by is_valid because
        # token_count > prefill_req_count * (max_sequence_length - 1).
        decode_only_cases = [
            (0, [80]),
            (1, [80]),
            (2, [80, 1]),
            (4, [80, 40, 20, 1]),
            (8, [80, 40, 20, 10, 4, 2, 1]),
            (16, [80, 40, 20, 10, 4, 2, 1]),
            (32, [80, 40, 20, 10, 4, 2, 1]),
        ]
        non_decode_cases = [
            (0, [80]),
            (1, [80]),
            (2, [80, 1]),
            (4, [80, 40, 20, 1]),
            (8, [1024, 512, 256, 80, 40, 20, 10, 4, 2, 1]),
            (16, [1024, 512, 256, 128, 80, 64, 40, 32, 20, 16, 10, 8, 4, 2, 1]),
            (32, [1024, 512, 256, 128, 80, 64, 40, 32, 20, 16, 10, 8, 4, 2, 1]),
        ]
        cases = non_decode_cases if use_non_decode else decode_only_cases

        for num_cuda_graphs, expected_cuda_graph_token_counts in cases:

            # Build cuda graphs (inside dynamic engine).
            env = self._build_test_env(
                DynamicEngineTestConfig(
                    context_buffer_size_gb=0.01,
                    num_cuda_graphs=num_cuda_graphs,
                    use_cuda_graphs_for_non_decode_steps=use_non_decode,
                    cuda_graph_all_prefills=use_non_decode,
                    cuda_graph_sizing_distribution=CudaGraphSizingDistribution.EXPONENTIAL,
                )
            )
            actual_cuda_graph_token_counts = env.engine.context.cuda_graph_token_counts
            assert actual_cuda_graph_token_counts == expected_cuda_graph_token_counts, (
                "num_cuda_graphs %d use_non_decode=%s ... cuda_graph_token_counts: "
                "expected %s, found %s."
                % (
                    num_cuda_graphs,
                    use_non_decode,
                    expected_cuda_graph_token_counts,
                    actual_cuda_graph_token_counts,
                )
            )

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize("model_provider", ["gpt", "hybrid"])
    @torch.inference_mode()
    def test_generate_function(self, model_provider: str) -> None:
        """Test the generate function that processes multiple prompts at once."""
        skip_if_mamba_sequence_packing_not_available(model_provider)

        # Set up test environment
        test_config = DynamicEngineTestConfig(
            num_requests=4,
            max_prompt_length=8,
            num_tokens_to_generate=4,
            model_provider=model_provider,
        )
        env = self._build_test_env(test_config)

        # Create string prompts (just mock strings, since the test environment mocks the tokenizer)
        prompts = ["prompt1", "prompt2", "prompt3", "prompt4"]

        # Mock the tokenize_prompt method to return predictable token sequences
        def mock_tokenize_prompt(tokenizer, prompt, add_BOS=False):
            # Return a token sequence based on the prompt number
            prompt_num = int(prompt[-1])
            return [10 + i for i in range(prompt_num + 2)]

        env.engine.controller.tokenize_prompt = mock_tokenize_prompt

        # Call the generate function.
        # It's safe to use request 0's sampling params here because all sampling
        # params are identical as long as use_fixed_output_lengths == False.
        finished_requests = env.engine.generate(prompts, env.requests[0].sampling_params)

        # Verify results
        assert len(finished_requests) == len(
            prompts
        ), "Should return same number of finished requests as prompts"

        request_ids = [r.request_id for r in finished_requests]
        assert request_ids == sorted(
            request_ids
        ), f"Request ids are not in sorted order: {request_ids}"

        # Check each request was processed
        for i, request in enumerate(finished_requests):
            # Verify each request has generated tokens
            assert len(request.generated_tokens) > 0, f"Request {i} should have generated tokens"
            assert request.status == Status.COMPLETED, f"Request {i} should be completed"

    @pytest.mark.internal
    @pytest.mark.asyncio
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    async def test_run_engine(self):
        """
        Test asynchronously adding and waiting for requests while the engine is
        running continuously.
        """
        # Have to wrap inference mode in-line because async functions are not supported
        with torch.inference_mode():
            # Test environment.
            test_config = DynamicEngineTestConfig(num_requests=8, use_fixed_output_lengths=True)
            env = self._build_test_env(test_config)

            engine_task = asyncio.create_task(env.engine.run_engine())

            request_completion_futures: Dict[int, asyncio.Future[DynamicInferenceRequest]] = {}

            # Add requests to engine.
            for request in tqdm(env.requests, "add requests"):
                request_completion_futures[request.request_id] = env.engine._add_request(request)

            # Wait for all requests to complete.
            await asyncio.gather(*request_completion_futures.values())

            # Verify that all request outputs were set.
            for request_id, fut in request_completion_futures.items():
                num_tokens_to_generate = env.requests[
                    request_id
                ].sampling_params.num_tokens_to_generate
                request = fut.result()
                assert request.generated_length == num_tokens_to_generate, (
                    f"Request {request_id} expected to generate {num_tokens_to_generate} "
                    f"tokens but generated {request.generated_length}"
                )

            engine_task.cancel()

    @pytest.mark.internal
    @pytest.mark.asyncio
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    async def test_async_sched_run_engine_accepts_request_during_overlap(self):
        """Verify async overlap yields so a new request can enter a running engine."""
        with torch.inference_mode():
            test_config = DynamicEngineTestConfig(
                num_requests=2,
                min_prompt_length=4,
                max_prompt_length=4,
                num_tokens_to_generate=16,
                async_sched_mode=AsyncScheduleMode.ASYNC,
            )
            env = self._build_test_env(test_config)
            long_request, short_request = env.requests
            for request in env.requests:
                request.sampling_params.top_k = 1
                request.sampling_params.top_p = 0.0
                request.sampling_params.termination_id = -1
            short_request.sampling_params.num_tokens_to_generate = 2

            engine_task = asyncio.create_task(env.engine.run_engine())
            try:
                long_request_future = env.engine._add_request(long_request)

                while len(long_request.generated_tokens) < 2:
                    await asyncio.sleep(0)

                generated_count_at_submission = len(long_request.generated_tokens)
                short_request_future = env.engine._add_request(short_request)
                await asyncio.gather(long_request_future, short_request_future)

                assert generated_count_at_submission < 16
                assert len(short_request.generated_tokens) == 2
            finally:
                engine_task.cancel()
                await engine_task

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize(
        ("enable_chunked_prefill", "enable_prefix_caching"),
        [(True, False), (False, True), (True, True)],
    )
    @torch.inference_mode()
    def test_async_sched_prefix_caching_and_chunked_prefill_e2e(
        self, enable_chunked_prefill, enable_prefix_caching
    ):
        """Async output matches legacy for chunking, KV caching, and their combination."""

        def run(mode):
            test_config = DynamicEngineTestConfig(
                num_requests=0,
                num_tokens_to_generate=4,
                max_sequence_length=768,
                context_block_size_tokens=256,
                context_max_tokens=384 if enable_chunked_prefill else 1024,
                context_max_requests=4,
                enable_chunked_prefill=enable_chunked_prefill,
                enable_prefix_caching=enable_prefix_caching,
                async_sched_mode=mode,
            )
            env = self._build_test_env(test_config)
            prompt = torch.arange(512, dtype=torch.int64, device="cuda") % (
                test_config.vocab_size - 1
            )
            outputs = {}

            def add_request(request_id):
                env.engine.add_request(
                    request_id=request_id,
                    prompt=prompt.clone(),
                    sampling_params=SamplingParams(
                        num_tokens_to_generate=4, termination_id=-1, top_k=1, top_p=0.0
                    ),
                )

            add_request(0)
            env.engine.step_modern()
            add_request(1)
            while env.engine.has_unfinished_requests():
                result = env.engine.step_modern()
                for request in result["finished_requests"]:
                    outputs[request.request_id] = list(request.generated_tokens)
            return env.engine, outputs

        _, legacy_outputs = run(AsyncScheduleMode.LEGACY)
        async_engine, async_outputs = run(AsyncScheduleMode.ASYNC)

        assert async_outputs == legacy_outputs
        assert all(len(tokens) == 4 for tokens in async_outputs.values())
        assert async_engine.context.async_sched_step_count > 0
        if enable_prefix_caching:
            assert async_engine._prefill_tokens_skipped > 0

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize(
        "feature_config, sampling_backend, temperature, top_k, top_p, num_cuda_graphs",
        [
            pytest.param({}, "torch", 0.8, 10, 0.0, None, id="torch-eager-top-k"),
            pytest.param({}, "torch", 1.0, 0, 0.9, 2, id="torch-graphed-forward-top-p"),
            pytest.param({}, "flashinfer", 1.2, 0, 0.0, None, id="flashinfer-eager-unfiltered"),
            pytest.param({}, "flashinfer", 0.8, 10, 0.9, 2, id="flashinfer-graphed-forward"),
            pytest.param(
                {
                    "model_provider": "hybrid",
                    "num_speculative_tokens": 1,
                    "num_requests": 2,
                    "num_tokens_to_generate": 4,
                },
                "torch",
                0.8,
                8,
                0.0,
                None,
                id="mamba-mtp-top-k",
            ),
        ],
    )
    @torch.inference_mode()
    def test_async_sched_sampling_matches_legacy(
        self, feature_config, sampling_backend, temperature, top_k, top_p, num_cuda_graphs
    ):
        """Require seeded sampling parity across scheduling modes.

        Args:
            feature_config (dict): Additional cumulative feature configuration.
            sampling_backend (str): Sampling implementation under test.
            temperature (float): Sampling temperature used by every request.
            top_k (int): Top-k filter used by every request.
            top_p (float): Top-p filter used by every request.
            num_cuda_graphs (Optional[int]): Number of CUDA graph buckets, or
                `None` for eager execution.
        """
        if sampling_backend == "flashinfer":
            pytest.importorskip("flashinfer")
        if feature_config.get("model_provider") == "hybrid":
            skip_if_mamba_sequence_packing_not_available("hybrid")

        common_config = dict(
            num_requests=4,
            min_prompt_length=4,
            max_prompt_length=4,
            num_tokens_to_generate=6,
            num_gap_steps=0,
            use_fixed_output_lengths=True,
            sampling_backend=sampling_backend,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            context_max_requests=8,
            num_cuda_graphs=num_cuda_graphs,
            force_build_cuda_graphs=num_cuda_graphs is not None,
            use_cuda_graphs_for_non_decode_steps=False,
        )
        common_config.update(feature_config)
        generated_tokens = {}
        final_env = None
        for mode in (AsyncScheduleMode.LEGACY, AsyncScheduleMode.ASYNC):
            final_env = self._run_test(async_sched_mode=mode, **common_config)
            assert all(request.status == Status.COMPLETED for request in final_env.requests)
            generated_tokens[mode] = [request.generated_tokens for request in final_env.requests]

        assert (
            generated_tokens[AsyncScheduleMode.ASYNC] == generated_tokens[AsyncScheduleMode.LEGACY]
        )

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize("sampling_backend", ["torch", "flashinfer"])
    @pytest.mark.parametrize(
        "top_k, top_p", [(4, 0.0), (4, 0.7), (1, 0.7)], ids=["top-k", "top-k-top-p", "greedy-top-p"]
    )
    @torch.inference_mode()
    def test_filtered_request_is_served_next_to_plain_request(self, sampling_backend, top_k, top_p):
        """Top-k and top-p together sample top-p over the renormalized top-k set, on any backend.

        Top-4 then top-0.7 keeps {0, 1, 2} of the fixed logits; the plain request in the same
        batch must finish too.
        """
        if sampling_backend == "flashinfer":
            pytest.importorskip("flashinfer")
        env = self._build_test_env(
            DynamicEngineTestConfig(
                num_requests=0,
                min_prompt_length=3,
                max_prompt_length=3,
                num_tokens_to_generate=8,
                sampling_backend=sampling_backend,
            )
        )
        _use_fixed_sampling_logits(env)
        params = [
            SamplingParams(num_tokens_to_generate=8, termination_id=-1),
            SamplingParams(num_tokens_to_generate=8, termination_id=-1, top_k=top_k, top_p=top_p),
        ]

        finished = _serve_requests(env, [[1, 2, 3], [4, 5, 6]], params)

        assert _sampling_support(1.0, 4, 0.7) == {0, 1, 2}
        for request_id, request_params in enumerate(params):
            request = finished[request_id]
            assert request.status == Status.COMPLETED
            assert len(request.generated_tokens) == 8
            support = _sampling_support(1.0, request_params.top_k, request_params.top_p)
            assert set(request.generated_tokens) <= support

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize(
        "sampling_backend, top_p",
        [("torch", 0.7), ("flashinfer", 0.7), ("torch", 0.0)],
        ids=["torch-top-p", "flashinfer-top-p", "torch-no-top-p"],
    )
    @pytest.mark.parametrize("beyond", [0, 1000], ids=["vocab", "beyond-vocab"])
    @torch.inference_mode()
    def test_top_k_keeping_the_whole_vocabulary_is_served(self, sampling_backend, top_p, beyond):
        """A top-k at or above the vocabulary is served as no top-k, next to a plain request.

        The engine admits it as no top-k, keeping any top-p. The torch backend asserted on it
        inside the step: on the vocabulary alone, or first on the top-k + top-p check.
        """
        if sampling_backend == "flashinfer":
            pytest.importorskip("flashinfer")
        env = self._build_test_env(
            DynamicEngineTestConfig(
                num_requests=0,
                min_prompt_length=3,
                max_prompt_length=3,
                num_tokens_to_generate=8,
                sampling_backend=sampling_backend,
            )
        )
        _use_fixed_sampling_logits(env)
        top_k = env.engine.controller.vocab_size + beyond
        params = [
            SamplingParams(num_tokens_to_generate=8, termination_id=-1),
            SamplingParams(num_tokens_to_generate=8, termination_id=-1, top_k=top_k, top_p=top_p),
        ]

        finished = _serve_requests(env, [[1, 2, 3], [4, 5, 6]], params)

        assert finished[1].sampling_params.top_k == 0
        for request_id, request_params in enumerate(params):
            request = finished[request_id]
            assert request.status == Status.COMPLETED
            assert len(request.generated_tokens) == 8
            support = _sampling_support(1.0, 0, request_params.top_p)
            assert set(request.generated_tokens) <= support

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize(
        "generation_config, filters",
        [
            pytest.param({"temperature": 0.6, "top_p": 0.95}, (0, 0.95), id="top-p"),
            pytest.param(
                {"temperature": 0.6, "top_p": 0.95, "top_k": 20}, (20, 0.95), id="top-k-top-p"
            ),
            pytest.param({"do_sample": False, "top_p": 0.9}, (1, 0.0), id="do-sample-false-top-p"),
        ],
    )
    def test_generation_config_sampling_defaults_are_served(self, generation_config, filters):
        """A request that omits its filters gets the model card's, and the engine serves them.

        `/v1/completions` resolves Qwen-style `generation_config.json` defaults to both top-k and
        top-p, and `do_sample: false` to top-k 1 next to a declared top-p: a greedy request, whose
        top-p reads 0.0.
        """
        pytest.importorskip("quart")
        from tests.unit_tests.inference.test_endpoints_common import (
            COMPLETIONS_PATH,
            ReplyingClient,
            Tokenizer,
            build_app,
        )

        tokenizer = Tokenizer()
        tokenizer.generation_config = generation_config
        client = ReplyingClient()
        app = build_app(COMPLETIONS_PATH, client, tokenizer=tokenizer)
        # A private loop: asyncio.run() would also clear the loop the engine was built on.
        loop = asyncio.new_event_loop()
        try:
            response = loop.run_until_complete(
                app.test_client().post(COMPLETIONS_PATH, json={"prompt": "hi", "max_tokens": 8})
            )
        finally:
            loop.close()
        assert response.status_code == 200
        (params,) = client.sampling_params
        assert (params.top_k, params.top_p) == filters

        env = self._build_test_env(
            DynamicEngineTestConfig(
                num_requests=0, min_prompt_length=2, max_prompt_length=4, num_tokens_to_generate=8
            )
        )
        _use_fixed_sampling_logits(env)
        with torch.inference_mode():
            finished = _serve_requests(env, client.prompt_tokens, [params])

        assert finished[0].status == Status.COMPLETED
        assert finished[0].generated_tokens
        support = _sampling_support(params.temperature, params.top_k, params.top_p)
        assert set(finished[0].generated_tokens) <= support

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize(
        "num_cuda_graphs, float16_module",
        [
            pytest.param(None, True, id="float16-module"),
            pytest.param(None, False, id="unwrapped-model"),
            pytest.param(1, True, id="cuda-graphs"),
        ],
    )
    @torch.inference_mode()
    def test_torch_sampling_scales_logits_in_fp32(
        self, monkeypatch, num_cuda_graphs, float16_module
    ):
        """The torch backend divides fp32(logits) by the temperature, whatever dtype arrives.

        Since #8235 the model emits fp32 logits in inference mode and the local CUDA-graph
        logits buffer (like the PP > 1 broadcast) holds fp32, so every configuration hands
        the sampler fp32; `test_temperature_scaling_runs_in_fp32` covers bf16 and fp16 input.
        """
        graph_config = dict(
            num_cuda_graphs=num_cuda_graphs,
            force_build_cuda_graphs=True,
            context_max_requests=32,
            use_cuda_graphs_for_non_decode_steps=False,
        )
        env = self._build_test_env(
            DynamicEngineTestConfig(
                num_requests=0,
                min_prompt_length=4,
                max_prompt_length=4,
                num_tokens_to_generate=4,
                sampling_backend="torch",
                **(graph_config if num_cuda_graphs else {}),
            )
        )
        controller = env.engine.controller
        assert controller._enable_cuda_graph == bool(num_cuda_graphs)
        if float16_module:
            # Float16Module's last-stage upcast of the model output.
            model = controller.inference_wrapped_model.model
            forward = model.forward
            model.forward = lambda *args, **kwargs: forward(*args, **kwargs).float()

        records = []
        filter_logits = TorchSampling.filter_logits

        def recording_filter_logits(logits, temperature, top_k, top_p, **kwargs):
            scaled = filter_logits(logits, temperature, top_k, top_p, **kwargs)
            records.append((logits.clone(), temperature, scaled.clone()))
            return scaled

        monkeypatch.setattr(TorchSampling, "filter_logits", staticmethod(recording_filter_logits))
        params = [
            SamplingParams(num_tokens_to_generate=4, termination_id=-1, temperature=0.7)
            for _ in range(2)
        ]

        finished = _serve_requests(env, [[1, 2, 3, 4], [2, 3, 4, 5]], params)

        assert len(finished) == 2 and records
        for logits, temperature, scaled in records:
            assert logits.dtype == torch.float32
            assert temperature == pytest.approx(0.7)
            assert scaled.dtype == torch.float32
            assert torch.equal(scaled, logits.float() / temperature)

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize(
        "feature_config, sampling_backend, logprobs_mode, skip_prompt_log_probs, num_cuda_graphs",
        [
            pytest.param({}, "torch", "raw_logprobs", False, None, id="torch-raw-prompt"),
            pytest.param({}, "torch", "processed_logprobs", True, 2, id="torch-processed-graph"),
            pytest.param({}, "flashinfer", "raw_logprobs", False, None, id="flashinfer-raw-prompt"),
            pytest.param(
                {}, "flashinfer", "processed_logprobs", True, 2, id="flashinfer-processed-graph"
            ),
            pytest.param(
                {
                    "model_provider": "hybrid",
                    "num_speculative_tokens": 1,
                    "num_requests": 2,
                    "num_tokens_to_generate": 4,
                },
                "torch",
                "raw_logprobs",
                True,
                None,
                id="mamba-mtp-raw",
            ),
        ],
    )
    @torch.inference_mode()
    def test_async_sched_log_probs_match_legacy(
        self,
        feature_config,
        sampling_backend,
        logprobs_mode,
        skip_prompt_log_probs,
        num_cuda_graphs,
    ):
        """Require prompt and generated logprob parity across scheduling modes.

        Args:
            feature_config (dict): Additional cumulative feature configuration.
            sampling_backend (str): Sampling implementation under test.
            logprobs_mode (str): Raw or sampling-processed logprob mode.
            skip_prompt_log_probs (bool): Whether to omit prompt logprobs.
            num_cuda_graphs (Optional[int]): Number of CUDA graph buckets.
        """
        if sampling_backend == "flashinfer":
            pytest.importorskip("flashinfer")
        if feature_config.get("model_provider") == "hybrid":
            skip_if_mamba_sequence_packing_not_available("hybrid")

        common_config = dict(
            num_requests=4,
            min_prompt_length=4,
            max_prompt_length=4,
            num_tokens_to_generate=6,
            num_gap_steps=0,
            use_fixed_output_lengths=True,
            model_provider="gpt",
            sampling_backend=sampling_backend,
            temperature=0.8,
            top_k=8,
            return_log_probs=True,
            logprobs_mode=logprobs_mode,
            materialize_only_last_token_logits=skip_prompt_log_probs,
            skip_prompt_log_probs=skip_prompt_log_probs,
            context_max_requests=8,
            num_cuda_graphs=num_cuda_graphs,
            force_build_cuda_graphs=num_cuda_graphs is not None,
            use_cuda_graphs_for_non_decode_steps=False,
        )
        common_config.update(feature_config)
        outputs = {}
        for mode in AsyncScheduleMode:
            env = self._run_test(async_sched_mode=mode, **common_config)
            outputs[mode] = [
                (request.generated_tokens, request.prompt_log_probs, request.generated_log_probs)
                for request in env.requests
            ]

        legacy_outputs = outputs[AsyncScheduleMode.LEGACY]
        for legacy, actual in zip(legacy_outputs, outputs[AsyncScheduleMode.ASYNC]):
            assert actual[0] == legacy[0]
            assert (actual[1] or []) == pytest.approx(legacy[1] or [])
            assert actual[2] == pytest.approx(legacy[2])

    def _run_stop_word_schedule(
        self,
        test_config: DynamicEngineTestConfig,
        stop_word: Optional[str] = None,
        detokenize_stop_sequence: bool = False,
    ) -> DynamicEngineTestEnv:
        """Run a schedule where only the first request has a string stop word.

        Args:
            test_config (DynamicEngineTestConfig): Engine configuration for the run.
            stop_word (Optional[str]): Whitespace-delimited token IDs used as the stop word.
            detokenize_stop_sequence (bool): Whether the completed output retains the stop word.

        Returns:
            DynamicEngineTestEnv: Completed test environment.
        """
        env = self._build_test_env(test_config)
        env.engine.controller.tokenizer.bos = None
        env.engine.controller.tokenizer.tokenize = lambda text: [
            int(token_id) for token_id in text.split()
        ]

        for request_idx, request in enumerate(env.requests):
            request.sampling_params.termination_id = -1
            request.sampling_params.detokenize_stop_sequence = detokenize_stop_sequence
            if request_idx == 0 and stop_word is not None:
                request.sampling_params.stop_words = [stop_word]
            env.engine._add_request(request)

        while env.engine.has_unfinished_requests():
            env.engine.step_modern()

        return env

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize(
        "sampling_backend,num_cuda_graphs,detokenize_stop_sequence",
        [
            pytest.param("torch", None, True, id="torch-eager-keep"),
            pytest.param("torch", 2, False, id="torch-graph-strip"),
            pytest.param("flashinfer", None, False, id="flashinfer-eager-strip"),
            pytest.param("flashinfer", 2, True, id="flashinfer-graph-keep"),
        ],
    )
    @torch.inference_mode()
    def test_async_sched_stop_words_match_legacy(
        self, sampling_backend, num_cuda_graphs, detokenize_stop_sequence
    ):
        """Require string stop-word parity while survivor requests keep decoding.

        Args:
            sampling_backend (str): Sampling backend under test.
            num_cuda_graphs (Optional[int]): CUDA graph bucket count, or ``None`` for eager mode.
            detokenize_stop_sequence (bool): Whether completed output retains the stop word.
        """
        if sampling_backend == "flashinfer":
            pytest.importorskip("flashinfer")

        common_config = dict(
            num_requests=4,
            min_prompt_length=4,
            max_prompt_length=4,
            num_tokens_to_generate=8,
            num_gap_steps=0,
            model_provider="gpt",
            sampling_backend=sampling_backend,
            temperature=1.0,
            top_k=1,
            context_max_requests=8,
            num_cuda_graphs=num_cuda_graphs,
            force_build_cuda_graphs=num_cuda_graphs is not None,
            use_cuda_graphs_for_non_decode_steps=False,
        )

        probe_env = self._run_stop_word_schedule(
            DynamicEngineTestConfig(async_sched_mode=AsyncScheduleMode.LEGACY, **common_config)
        )
        stop_word_ids = probe_env.requests[0].generated_tokens[2:4]
        stop_word = " ".join(str(token_id) for token_id in stop_word_ids)

        legacy_env = self._run_stop_word_schedule(
            DynamicEngineTestConfig(async_sched_mode=AsyncScheduleMode.LEGACY, **common_config),
            stop_word,
            detokenize_stop_sequence,
        )
        async_env = self._run_stop_word_schedule(
            DynamicEngineTestConfig(async_sched_mode=AsyncScheduleMode.ASYNC, **common_config),
            stop_word,
            detokenize_stop_sequence,
        )

        legacy_tokens = [request.generated_tokens for request in legacy_env.requests]
        async_tokens = [request.generated_tokens for request in async_env.requests]
        assert async_tokens == legacy_tokens
        assert len(async_tokens[0]) < common_config["num_tokens_to_generate"]
        if detokenize_stop_sequence:
            assert async_tokens[0][-len(stop_word_ids) :] == stop_word_ids
        assert async_env.engine.context.async_sched_step_count > 0
        assert async_env.engine.context.async_sched_compaction_step_count > 0

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.skipif(not is_te_min_version("2.2.0"), reason="TE 2.2.0 is required")
    @pytest.mark.parametrize("model_provider", ["gpt", "hybrid"])
    def test_fp8_inference(self, model_provider: str):
        skip_if_mamba_sequence_packing_not_available(model_provider)

        fp8_available, reason_for_no_fp8 = check_fp8_support()
        if not fp8_available:
            pytest.skip(reason_for_no_fp8)

        self._run_test(model_provider=model_provider, fp8=True, hidden_size=128)

    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    def test_return_log_probs(self):
        """Verify that log probs are returned and computed correctly."""
        # Returning log probs requires materializing the full prompt logits or
        # explicitly disabling prompt logits.
        with pytest.raises(AssertionError):
            env = self._run_test(return_log_probs=True, materialize_only_last_token_logits=True)

        # Test with full logits materialization
        env = self._run_test(
            return_log_probs=True,
            materialize_only_last_token_logits=False,
            num_tokens_to_generate=5,
        )

        # Validate log probs for each completed request
        for request in env.requests:
            if request.status != Status.COMPLETED:
                continue

            # Validate prompt log probs
            if request.prompt_log_probs is not None and len(request.prompt_log_probs) > 0:
                prompt_len = len(request.prompt_tokens)
                # Should have log probs for all tokens except the first one
                assert len(request.prompt_log_probs) == prompt_len - 1, (
                    f"Request {request.request_id}: Expected {prompt_len - 1} prompt log probs, "
                    f"got {len(request.prompt_log_probs)}"
                )

                # Validate each prompt log prob
                for i, log_prob in enumerate(request.prompt_log_probs):
                    assert not math.isnan(
                        log_prob
                    ), f"Request {request.request_id}, prompt token {i}: log_prob is NaN"
                    assert not math.isinf(
                        log_prob
                    ), f"Request {request.request_id}, prompt token {i}: log_prob is inf"
                    assert log_prob <= 0.0, (
                        f"Request {request.request_id}, prompt token {i}: "
                        f"log_prob {log_prob} should be <= 0"
                    )
                    assert log_prob >= -50.0, (
                        f"Request {request.request_id}, prompt token {i}: "
                        f"log_prob {log_prob} is unreasonably small"
                    )

            # Validate generated log probs
            assert (
                request.generated_log_probs is not None
            ), f"Request {request.request_id}: generated_log_probs should not be None"
            assert len(request.generated_log_probs) == len(request.generated_tokens), (
                f"Request {request.request_id}: Expected {len(request.generated_tokens)} "
                f"generated log probs, got {len(request.generated_log_probs)}"
            )

            # Validate each generated log prob
            for i, log_prob in enumerate(request.generated_log_probs):
                assert not math.isnan(
                    log_prob
                ), f"Request {request.request_id}, generated token {i}: log_prob is NaN"
                assert not math.isinf(
                    log_prob
                ), f"Request {request.request_id}, generated token {i}: log_prob is inf"
                assert log_prob <= 0.0, (
                    f"Request {request.request_id}, generated token {i}: "
                    f"log_prob {log_prob} should be <= 0"
                )
                assert log_prob >= -50.0, (
                    f"Request {request.request_id}, generated token {i}: "
                    f"log_prob {log_prob} is unreasonably small"
                )

            # Validate that all generated tokens are valid
            for i, token_id in enumerate(request.generated_tokens):
                assert 0 <= token_id < env.config.vocab_size, (
                    f"Request {request.request_id}, token {i}: token_id {token_id} "
                    f"is out of valid range [0, {env.config.vocab_size})"
                )

        # Test with skipping prompt log probs
        env = self._run_test(
            return_log_probs=True,
            materialize_only_last_token_logits=True,
            skip_prompt_log_probs=True,
            num_tokens_to_generate=5,
        )

        # Validate that prompt log probs are empty/None when skipped
        for request in env.requests:
            if request.status != Status.COMPLETED:
                continue

            # When skip_prompt_log_probs is True, prompt_log_probs should be empty
            assert request.prompt_log_probs is None or len(request.prompt_log_probs) == 0, (
                f"Request {request.request_id}: prompt_log_probs should be empty when "
                f"skip_prompt_log_probs=True, but got {len(request.prompt_log_probs)} items"
            )

            # Generated log probs should still be present
            assert (
                request.generated_log_probs is not None and len(request.generated_log_probs) > 0
            ), f"Request {request.request_id}: generated_log_probs should be present"

            # Validate generated log probs are still valid
            for i, log_prob in enumerate(request.generated_log_probs):
                assert not math.isnan(log_prob) and not math.isinf(log_prob), (
                    f"Request {request.request_id}, generated token {i}: "
                    f"log_prob {log_prob} is invalid"
                )
                assert -50.0 <= log_prob <= 0.0, (
                    f"Request {request.request_id}, generated token {i}: "
                    f"log_prob {log_prob} is out of expected range [-50.0, 0.0]"
                )

    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize("async_sched_mode", list(AsyncScheduleMode))
    @torch.inference_mode()
    def test_return_prompt_log_probs_with_zero_tokens_to_generate(
        self, async_sched_mode: AsyncScheduleMode
    ):
        """Prompt log probs must be returned when scoring only (num_tokens_to_generate=0).

        Regression test for a prefill-step trimming bug: when a request generates
        no tokens, the end-of-generation trim set ``keep=0`` and front-sliced
        ``request_log_probs[:0]``, discarding every prompt log prob (in a prefill
        step ``request_log_probs`` covers the whole prompt, with the disposable
        sampled-token log prob at the tail). The fix trims the excess *trailing*
        log probs instead. This is the path exercised by loglikelihood / echo
        evaluations (e.g. lm-eval-harness sends ``max_tokens=0``).

        Args:
            async_sched_mode (AsyncScheduleMode): Scheduling mode under test.
        """
        env = self._run_test(
            return_log_probs=True,
            materialize_only_last_token_logits=False,
            skip_prompt_log_probs=False,
            num_tokens_to_generate=0,
            async_sched_mode=async_sched_mode,
        )

        validated_any = False
        for request in env.requests:
            if request.status != Status.COMPLETED:
                continue

            # No tokens were requested, so none should be generated.
            assert len(request.generated_tokens) == 0, (
                f"Request {request.request_id}: expected 0 generated tokens, "
                f"got {len(request.generated_tokens)}"
            )
            assert request.generated_log_probs is None or len(request.generated_log_probs) == 0, (
                f"Request {request.request_id}: expected no generated log probs, got "
                f"{len(request.generated_log_probs) if request.generated_log_probs else 0}"
            )

            # The full set of prompt log probs (all tokens except the first) must
            # still be present -- before the fix this list was empty.
            prompt_len = len(request.prompt_tokens)
            assert request.prompt_log_probs is not None, (
                f"Request {request.request_id}: prompt_log_probs should not be None "
                f"when scoring with num_tokens_to_generate=0"
            )
            assert len(request.prompt_log_probs) == prompt_len - 1, (
                f"Request {request.request_id}: Expected {prompt_len - 1} prompt log probs, "
                f"got {len(request.prompt_log_probs)}"
            )
            for i, log_prob in enumerate(request.prompt_log_probs):
                assert (
                    log_prob is not None
                ), f"Request {request.request_id}, prompt token {i}: log_prob is None"
                assert not math.isnan(log_prob) and not math.isinf(
                    log_prob
                ), f"Request {request.request_id}, prompt token {i}: log_prob {log_prob} invalid"
                assert -50.0 <= log_prob <= 0.0, (
                    f"Request {request.request_id}, prompt token {i}: "
                    f"log_prob {log_prob} is out of expected range [-50.0, 0.0]"
                )
            validated_any = True

        assert validated_any, "No completed requests were validated"

    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    def test_log_probs_token_correspondence(self):
        """
        Verify that log probabilities correspond to the actual sampled tokens.
        This test checks that the log probability reported for each token actually
        corresponds to that token's probability in the distribution.
        """
        # Run test with log probs enabled
        env = self._run_test(
            return_log_probs=True,
            materialize_only_last_token_logits=False,
            num_tokens_to_generate=5,
            num_requests=4,
        )

        # For each completed request
        for request in env.requests:
            if request.status != Status.COMPLETED:
                continue

            # Check that we have log probs for generated tokens
            assert request.generated_log_probs is not None
            assert len(request.generated_log_probs) == len(request.generated_tokens)

            # Verify log probs are valid and in reasonable range
            for i, (token_id, log_prob) in enumerate(
                zip(request.generated_tokens, request.generated_log_probs)
            ):
                # Basic validity checks
                assert not math.isnan(
                    log_prob
                ), f"Request {request.request_id}, token {i}: log_prob is NaN"
                assert not math.isinf(
                    log_prob
                ), f"Request {request.request_id}, token {i}: log_prob is inf"

                # Log probabilities should be <= 0 (since prob <= 1)
                assert log_prob <= 0.0, (
                    f"Request {request.request_id}, token {i}: "
                    f"log_prob {log_prob} should be <= 0"
                )

                # Check reasonable range (not too negative)
                # Using a more lenient threshold since actual model outputs can vary
                assert log_prob >= -100.0, (
                    f"Request {request.request_id}, token {i}: "
                    f"log_prob {log_prob} is unreasonably small"
                )

                # Token ID should be valid
                assert 0 <= token_id < env.config.vocab_size, (
                    f"Request {request.request_id}, token {i}: "
                    f"token_id {token_id} is out of range [0, {env.config.vocab_size})"
                )

            # Check prompt log probs if available
            if request.prompt_log_probs is not None and len(request.prompt_log_probs) > 0:
                expected_prompt_log_probs = len(request.prompt_tokens) - 1
                assert len(request.prompt_log_probs) == expected_prompt_log_probs, (
                    f"Request {request.request_id}: Expected {expected_prompt_log_probs} "
                    f"prompt log probs, got {len(request.prompt_log_probs)}"
                )

                for i, log_prob in enumerate(request.prompt_log_probs):
                    assert not math.isnan(log_prob) and not math.isinf(log_prob)
                    assert -100.0 <= log_prob <= 0.0

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    def test_num_tokens_total(self):
        """Simple test, but using num_tokens_total instead of num_tokens_to_generate."""
        # Run test.
        env = self._run_test(
            num_tokens_to_generate=None, num_tokens_total=20, use_fixed_output_lengths=True
        )

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.skip(
        reason="activate for `megatron-core >= 0.16`, after fixing "
        "`raise TokenOverflowError(is_transient=False)` compatibility with "
        "legacy tests."
    )
    def test_events(self):
        """Test events."""
        env = self._run_test(
            num_requests=16,
            max_prompt_length=10,
            num_tokens_to_generate=32,
            context_buffer_size_gb=0.001,  # 0.001, # 8 blocks
            context_max_tokens=8,
            num_gap_steps=1,
        )

        expected_event_types = [
            ['ADD_ENGINE', 'ADD_CONTEXT', 'FINISH'],
            ['ADD_ENGINE', 'ADD_CONTEXT', 'FINISH'],
            ['ADD_ENGINE', 'ADD_CONTEXT', 'FINISH'],
            ['ADD_ENGINE', 'ERROR_NONTRANSIENT', 'FAIL'],
            ['ADD_ENGINE', 'ADD_CONTEXT', 'FINISH'],
            ['ADD_ENGINE', 'ADD_CONTEXT', 'FINISH'],
            ['ADD_ENGINE', 'ADD_CONTEXT', 'FINISH'],
            ['ADD_ENGINE', 'ERROR_NONTRANSIENT', 'FAIL'],
            ['ADD_ENGINE', 'ERROR_NONTRANSIENT', 'FAIL'],
            ['ADD_ENGINE', 'ERROR_NONTRANSIENT', 'FAIL'],
            ['ADD_ENGINE', 'ADD_CONTEXT', 'FINISH'],
            ['ADD_ENGINE', 'ADD_CONTEXT', 'FINISH'],
            ['ADD_ENGINE', 'ADD_CONTEXT', 'FINISH'],
            ['ADD_ENGINE', 'ERROR_NONTRANSIENT', 'FAIL'],
            ['ADD_ENGINE', 'ERROR_NONTRANSIENT', 'FAIL'],
            ['ADD_ENGINE', 'ADD_CONTEXT', 'FINISH'],
        ]
        result_event_types = [
            [e.type.name for e in r.events if e.type.name != 'GENERATED_TOKEN']
            for r in env.requests
        ]
        assert result_event_types == expected_event_types

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    def test_event_timestamps(self):
        """Test that events are recorded with sensical timestamps.

        Verifies:
        1. Completed requests have ADD_ENGINE, ADD_CONTEXT, GENERATED_TOKEN(s), FINISH events
        2. Event timestamps are monotonically increasing
        3. TTFT (time-to-first-token) can be computed as first GENERATED_TOKEN - ADD_ENGINE
        """
        num_tokens_to_generate = 8
        env = self._run_test(
            num_requests=4,
            max_prompt_length=16,
            num_tokens_to_generate=num_tokens_to_generate,
            context_buffer_size_gb=0.1,
            num_gap_steps=0,
            track_generated_token_events=True,
        )

        # All requests should complete with this generous config (large buffer, no gap steps).
        assert all(r.status == Status.COMPLETED for r in env.requests)
        for request in env.requests:

            # Verify event types for completed requests
            event_types = [e.type.name for e in request.events]
            # Should be: ADD_ENGINE, ADD_CONTEXT, GENERATED_TOKEN (repeated), FINISH
            assert (
                event_types[0] == 'ADD_ENGINE'
            ), f"Request {request.request_id}: first event should be ADD_ENGINE, got {event_types[0]}"
            assert (
                event_types[1] == 'ADD_CONTEXT'
            ), f"Request {request.request_id}: second event should be ADD_CONTEXT, got {event_types[1]}"
            assert (
                event_types[-1] == 'FINISH'
            ), f"Request {request.request_id}: last event should be FINISH, got {event_types[-1]}"
            # Check that GENERATED_TOKEN events are in the middle
            gen_token_count = event_types.count('GENERATED_TOKEN')
            assert gen_token_count == len(request.generated_tokens), (
                f"Request {request.request_id}: GENERATED_TOKEN count ({gen_token_count}) != "
                f"generated_tokens length ({len(request.generated_tokens)})"
            )

            # Verify timestamps are monotonically increasing
            timestamps = [e.timestamp for e in request.events]
            for i in range(1, len(timestamps)):
                assert timestamps[i] >= timestamps[i - 1], (
                    f"Request {request.request_id}: timestamp[{i}] ({timestamps[i]}) < "
                    f"timestamp[{i-1}] ({timestamps[i-1]})"
                )

            # Verify TTFT is positive and sensical (first GENERATED_TOKEN - ADD_ENGINE)
            add_engine_ts = request.events[0].timestamp
            first_token_ts = request.events[2].timestamp  # First GENERATED_TOKEN event
            assert (
                request.events[2].type.name == 'GENERATED_TOKEN'
            ), f"Request {request.request_id}: event[2] should be GENERATED_TOKEN"
            ttft = first_token_ts - add_engine_ts
            assert ttft >= 0, f"Request {request.request_id}: TTFT is negative ({ttft})"

            # Verify total request time is positive
            finish_ts = request.events[-1].timestamp
            total_time = finish_ts - add_engine_ts
            assert (
                total_time >= ttft
            ), f"Request {request.request_id}: total_time ({total_time}) < TTFT ({ttft})"

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    @pytest.mark.parametrize("ssm_mixer", ["mamba", "gdp"])
    def test_mamba_chunked_prefill(self, ssm_mixer):
        """
        Test chunked prefill with an SSM model (Mamba2 or Gated Delta Product).
        """
        skip_if_mamba_sequence_packing_not_available("hybrid", ssm_mixer)

        # Context max tokens = 50.
        test_config = DynamicEngineTestConfig(
            model_provider="hybrid",
            ssm_mixer=ssm_mixer,
            num_requests=0,
            num_tokens_to_generate=None,
            num_tokens_total=200,
            context_max_tokens=52,
            context_max_requests=5,
            context_block_size_tokens=256,
            enable_chunked_prefill=True,
            use_cuda_graphs_for_non_decode_steps=False,
        )

        env = self._build_test_env(test_config)
        ctx = env.engine.context

        # Mock the model forward function to avoid possible numerics issues
        # caused by random inputs
        model_instance = env.engine.controller.inference_wrapped_model.model
        model_instance.forward = partial(mock_forward, vocab_size=test_config.vocab_size)

        # Request 1: 150 tokens
        req1_tokens = torch.randint(0, test_config.vocab_size, (130,), device='cuda')
        req1 = DynamicInferenceRequest(
            request_id=1,
            prompt_tokens=req1_tokens,
            sampling_params=SamplingParams(num_tokens_to_generate=3),
        )

        # Request 2: 160 tokens
        req2_tokens = torch.randint(0, test_config.vocab_size, (160,), device='cuda')
        req2 = DynamicInferenceRequest(
            request_id=2,
            prompt_tokens=req2_tokens,
            sampling_params=SamplingParams(num_tokens_to_generate=1),
        )

        # Request 3: 24 tokens
        req3_tokens = torch.randint(0, test_config.vocab_size, (24,), device='cuda')
        req3 = DynamicInferenceRequest(
            request_id=3,
            prompt_tokens=req3_tokens,
            sampling_params=SamplingParams(num_tokens_to_generate=1),
        )

        # Add requests 1-3
        env.engine._add_request(req1)
        env.engine._add_request(req2)
        env.engine._add_request(req3)

        # Step 1: schedule and launch the first prefill chunk as the async primer.
        env.engine.step_modern()
        assert req1.finished_chunk_token_count == 52

        # Step 2: resolve the first chunk and launch the second chunk.
        env.engine.step_modern()
        assert req1.finished_chunk_token_count == 104

        # Verify that requests 2 and 3 are queued because request 1 is still running
        assert ctx.num_prefill_requests == 1
        active_ids = ctx.request_ids[: ctx.total_request_count].tolist()
        assert 1 in active_ids
        assert 2 not in active_ids
        assert 3 not in active_ids
        assert list(env.engine.waiting_request_ids) == [1, 2, 3]

        # Verify that active token count == max tokens
        assert ctx.active_token_count == 52

        # Verify that request 1 is the designated chunked prefill request
        assert ctx.chunked_prefill_request_id == 1

        # Step 3: resolve request 1's second chunk and launch the batch containing
        # request 1's final prefill chunk and request 2's first chunk.
        env.engine.step_modern()
        assert req1.finished_chunk_token_count == 104

        # Verify that request 2 got partially scheduled and is now
        # the designated chunked prefill request
        req2_idx = ctx.request_ids.tolist().index(2)
        assert req2_idx == 1
        assert ctx.num_prefill_requests == 2
        assert ctx.chunked_prefill_request_id == 2
        assert ctx.get_index_of_chunked_prefill_request() == req2_idx
        active_ids = ctx.request_ids[: ctx.total_request_count].tolist()
        assert 1 in active_ids
        assert 2 in active_ids
        assert 3 not in active_ids

        # Store the Mamba state tensor idx for request 2
        req2_mamba_idx = ctx.mamba_metadata.request_to_mamba_state_idx[req2_idx].item()

        # Verify that the active token count is the maximum token count
        assert ctx.active_token_count == 52

        # Step 4: resolve that mixed batch and launch request 1's decode with
        # request 2's next prefill chunk.
        env.engine.step_modern()
        assert req2.finished_chunk_token_count == 77

        # Verify that request 2 is still the first prefill request
        assert ctx.request_ids.tolist().index(2) == 1
        assert ctx.mamba_metadata.request_to_mamba_state_idx[1] == req2_mamba_idx

        # Verify that request 1 is running decode
        active_ids = ctx.request_ids[: ctx.total_request_count].tolist()
        assert ctx.num_decode_requests == 1
        assert 1 in active_ids

        # Verify that request 2 is still running prefill as the designated chunked prefill request
        assert ctx.num_prefill_requests == 1
        assert ctx.chunked_prefill_request_id == 2
        assert ctx.get_index_of_chunked_prefill_request() == 1

        # Verify that request 3 is still waiting
        assert 3 not in active_ids
        assert 3 in env.engine.waiting_request_ids

        # Verify that active token count == max tokens
        assert ctx.active_token_count == 52

        # Step 5: resolve that batch and launch the next decode/prefill batch.
        env.engine.step_modern()
        assert req2.finished_chunk_token_count == 128

        # Verify that request 2 is still the first prefill request
        assert ctx.request_ids.tolist().index(2) == 1
        assert ctx.mamba_metadata.request_to_mamba_state_idx[1] == req2_mamba_idx

        # Step 6: resolve request 1's final decode and launch request 2's final
        # prefill chunk together with request 3's first chunk.
        env.engine.step_modern()

        # Verify that request 1 has completed
        assert req1.status == Status.COMPLETED

        # Verify that request 2 is still the first prefill request
        assert ctx.request_ids.tolist().index(2) == 0
        assert ctx.mamba_metadata.request_to_mamba_state_idx[0] == req2_mamba_idx

        # Verify that request 3 is now scheduled as the chunked prefill request
        active_ids = ctx.request_ids[: ctx.total_request_count].tolist()
        assert 2 in active_ids
        assert 3 in active_ids
        assert ctx.chunked_prefill_request_id == 3
        req3_idx = active_ids.index(3)
        assert req3_idx == 1

        # Store the Mamba state tensor idx for request 3
        req3_mamba_idx = ctx.mamba_metadata.request_to_mamba_state_idx[req3_idx].item()

        assert req3.finished_chunk_token_count == 20

        # Step 7: resolve request 2's final prefill and launch request 3's final
        # prefill chunk.
        env.engine.step_modern()

        # Verify that request 2 has finished
        assert req2.status == Status.COMPLETED

        # Verify that request 3 is now the first prefill request
        req3_idx = ctx.request_ids.tolist().index(3)
        assert req3_idx == 0
        assert ctx.mamba_metadata.request_to_mamba_state_idx[0] == req3_mamba_idx

        # Step 8: resolve request 3's final prefill output.
        env.engine.step_modern()

        # Verify that request 3 has finished
        assert req3.status == Status.COMPLETED

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    def test_chunked_prefill_single_token_final_chunk(self):
        """Chunked prefill leaves a one-token final chunk rather than reshaping the split.

        Prompt of 513 tokens with a 256-token budget: chunks of 256, 256, then 1. Numerical
        correctness of one-token chunks is covered by
        test_single_token_prefill_chunks_match_unchunked_baseline.
        """
        prefill_chunk_size = 256
        prompt_len = 2 * prefill_chunk_size + 1

        test_config = DynamicEngineTestConfig(
            model_provider="gpt",
            num_requests=0,
            num_tokens_to_generate=None,
            num_tokens_total=prompt_len + 1,
            context_max_tokens=prefill_chunk_size,
            context_max_requests=1,
            context_block_size_tokens=256,
            enable_chunked_prefill=True,
            use_cuda_graphs_for_non_decode_steps=False,
        )

        env = self._build_test_env(test_config)
        ctx = env.engine.context

        # Mock the model forward function to avoid possible numerics issues
        model_instance = env.engine.controller.inference_wrapped_model.model
        model_instance.forward = partial(mock_forward, vocab_size=test_config.vocab_size)

        req = DynamicInferenceRequest(
            request_id=1,
            prompt_tokens=torch.randint(0, test_config.vocab_size, (prompt_len,), device='cuda'),
            sampling_params=SamplingParams(num_tokens_to_generate=1),
        )
        env.engine._add_request(req)

        env.engine.step_modern()
        assert ctx.request_query_lengths[0].item() == prefill_chunk_size
        assert req.finished_chunk_token_count == prefill_chunk_size

        env.engine.step_modern()
        assert ctx.request_query_lengths[0].item() == prefill_chunk_size
        assert req.finished_chunk_token_count == 2 * prefill_chunk_size

        env.engine.step_modern()
        assert ctx.num_prefill_requests == 1
        assert ctx.request_query_lengths[0].item() == 1

        env.engine.step_modern()
        assert ctx.num_prefill_requests == 0
        assert req.status == Status.COMPLETED

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    def test_chunked_prefill_schedules_single_token_chunk_into_leftover_budget(self):
        """A one-token leftover budget is used rather than deferring the next request.

        Max tokens per step is 256. Request A (255 tokens) leaves 1 token of budget, so
        request B (2 tokens) is split into two one-token chunks instead of waiting a step.
        """
        test_config = DynamicEngineTestConfig(
            model_provider="gpt",
            num_requests=0,
            num_tokens_to_generate=None,
            num_tokens_total=256,
            context_max_tokens=256,
            context_max_requests=2,
            context_block_size_tokens=256,
            enable_chunked_prefill=True,
            use_cuda_graphs_for_non_decode_steps=False,
        )

        env = self._build_test_env(test_config)
        ctx = env.engine.context

        # Mock the model forward function to avoid possible numerics issues
        model_instance = env.engine.controller.inference_wrapped_model.model
        model_instance.forward = partial(mock_forward, vocab_size=test_config.vocab_size)

        req_a = DynamicInferenceRequest(
            request_id=1,
            prompt_tokens=torch.randint(0, test_config.vocab_size, (255,), device='cuda'),
            sampling_params=SamplingParams(num_tokens_to_generate=1),
        )
        req_b = DynamicInferenceRequest(
            request_id=2,
            prompt_tokens=torch.randint(0, test_config.vocab_size, (2,), device='cuda'),
            sampling_params=SamplingParams(num_tokens_to_generate=1),
        )
        env.engine._add_request(req_a)
        env.engine._add_request(req_b)

        # Step 1: A's full prompt plus B's first token fill the 256-token budget.
        env.engine.step_modern()
        assert ctx.total_request_count == 2
        assert ctx.active_token_count == 256
        assert req_b.finished_chunk_token_count == 1
        assert ctx.request_query_lengths[1].item() == 1

        # Step 2: B's final one-token chunk.
        env.engine.step_modern()
        assert req_a.status == Status.COMPLETED
        assert ctx.request_ids[0].item() == 2
        assert ctx.request_query_lengths[0].item() == 1

        # Step 3: resolve B's prefill output.
        env.engine.step_modern()
        assert req_b.status == Status.COMPLETED
        assert len(env.engine.waiting_request_ids) == 0

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    def test_chunked_prefill_skips_request_when_token_budget_exhausted(self):
        """
        Test that chunked prefill scheduling leaves a waiting request untouched when the
        token batch is already full (active_token_count == max_tokens), instead of
        scheduling a zero-length chunk.

        This exercises the `token_partially_can_be_added` guard in the scheduler's entry
        condition. When a fully-admitted request fills the batch exactly to max_tokens, a
        following waiting request has zero token budget. Without the guard, the scheduler
        would compute token_budget = max_tokens - active_token_count = 0 and try to admit a
        0-token chunk, tripping `assert prefill_chunk_length > 0` in `add_request`.

        Scenario:
            - Max tokens per step: 16
            - Request A: 16-token prompt -> fully admitted, fills the batch exactly.
            - Request B: 8-token prompt  -> zero budget remains; must stay waiting.
        """
        max_tokens = 16

        test_config = DynamicEngineTestConfig(
            model_provider="gpt",
            num_requests=0,
            num_tokens_to_generate=None,
            num_tokens_total=max_tokens,
            context_max_tokens=max_tokens,
            context_max_requests=2,
            context_block_size_tokens=256,
            max_sequence_length=128,
            enable_chunked_prefill=True,
            use_cuda_graphs_for_non_decode_steps=False,
        )

        env = self._build_test_env(test_config)
        ctx = env.engine.context

        # Mock the model forward function to avoid possible numerics issues
        # caused by random inputs.
        model_instance = env.engine.controller.inference_wrapped_model.model
        model_instance.forward = partial(mock_forward, vocab_size=test_config.vocab_size)

        # Request A: prompt length == max_tokens, so it fills the batch exactly.
        req_a_tokens = torch.randint(0, test_config.vocab_size, (max_tokens,), device='cuda')
        req_a = DynamicInferenceRequest(
            request_id=1,
            prompt_tokens=req_a_tokens,
            sampling_params=SamplingParams(num_tokens_to_generate=1),
        )
        env.engine._add_request(req_a)

        # Request B: added after A, so it sits behind A in the waiting queue.
        req_b_tokens = torch.randint(0, test_config.vocab_size, (8,), device='cuda')
        req_b = DynamicInferenceRequest(
            request_id=2,
            prompt_tokens=req_b_tokens,
            sampling_params=SamplingParams(num_tokens_to_generate=1),
        )
        env.engine._add_request(req_b)

        # Schedule without crashing: A is fully admitted, B is left waiting.
        env.engine.schedule_waiting_requests()

        # Request A fully admitted and the batch is exactly full.
        assert ctx.active_token_count == max_tokens
        assert ctx.total_request_count == 1
        assert ctx.num_prefill_requests == 1
        # A was a full (non-chunked) admit, so no chunked prefill is in flight.
        assert ctx.chunked_prefill_request_id == -1

        # Request B got zero budget: untouched and still at the head of the waiting queue.
        assert req_b.finished_chunk_token_count == 0
        assert list(env.engine.waiting_request_ids) == [2]

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    def test_prefix_caching_single_token_effective_chunk(self):
        """A prefix-cache hit on all but the last prompt token computes only that token."""
        block_size = 16
        prompt_len = 17  # 1 full block (16) + 1 token

        test_config = DynamicEngineTestConfig(
            model_provider="gpt",
            num_requests=0,
            num_tokens_to_generate=1,
            context_max_tokens=256,
            context_max_requests=2,
            context_block_size_tokens=block_size,
            max_sequence_length=128,
            enable_chunked_prefill=True,
            enable_prefix_caching=True,
            use_cuda_graphs_for_non_decode_steps=False,
        )

        env = self._build_test_env(test_config)
        ctx = env.engine.context

        model_instance = env.engine.controller.inference_wrapped_model.model
        model_instance.forward = partial(mock_forward, vocab_size=test_config.vocab_size)

        req_a_tokens = torch.randint(0, test_config.vocab_size, (prompt_len,), device='cuda')

        # Request A: Populate the prefix cache (set to generate 10 tokens so it stays active)
        req_a = DynamicInferenceRequest(
            request_id=1,
            prompt_tokens=req_a_tokens,
            sampling_params=SamplingParams(num_tokens_to_generate=10),
            block_size_tokens=block_size,
            enable_prefix_caching=True,
        )

        # 1. Add Request A and launch its async primer. Scheduling registers its
        # complete block in the prefix cache.
        env.engine._add_request(req_a)
        env.engine.step_modern()

        # Request B: Same prompt, added AFTER Req A's blocks are registered
        req_b = DynamicInferenceRequest(
            request_id=2,
            prompt_tokens=req_a_tokens.clone(),
            sampling_params=SamplingParams(num_tokens_to_generate=1),
            block_size_tokens=block_size,
            enable_prefix_caching=True,
        )

        # 2. Add Request B. The next async step resolves Request A, then admits and
        # launches Request B using the cached block.
        env.engine._add_request(req_b)
        env.engine.step_modern()

        # The cached block is skipped in full, leaving a one-token chunk.
        req_b_idx = ctx.request_ids.tolist().index(2)
        assert ctx.request_query_lengths[req_b_idx].item() == 1
        assert req_b.num_cached_tokens == block_size

    @pytest.mark.internal
    @torch.inference_mode()
    def test_mamba_match_is_chunk_local_when_chunked_prefill_limits_kv_match(self):
        """Mamba restore depth is bounded to KV blocks assigned for the current chunk."""
        block_size = 256
        block_hashes = [111, 222]
        req = DynamicInferenceRequest(
            request_id=1,
            prompt_tokens=torch.arange(512, dtype=torch.int64, device='cuda'),
            sampling_params=SamplingParams(num_tokens_to_generate=1),
            block_size_tokens=block_size,
            enable_prefix_caching=True,
            precomputed_block_hashes=block_hashes,
        )

        # This simulates the old scheduler-side full-prompt Mamba match. The
        # context must ignore it and record the chunk-local executable count.
        req._mamba_num_matched_blocks = 2

        ctx = DynamicInferenceContext.__new__(DynamicInferenceContext)
        ctx.block_size_tokens = block_size
        ctx.enable_prefix_caching = True
        ctx.is_hybrid_model = True
        # This case is about the Mamba restore depth; the MTP draft plane is off, so neither
        # the speculative block reserve nor the draft-slot back-off applies.
        ctx.num_speculative_tokens = 0
        ctx.enable_mtp_kv_cache = False
        from megatron.core.inference.contexts.prefix_cache_registry import PrefixCacheRegistry

        ctx.prefix_cache_registry = PrefixCacheRegistry()
        ctx.prefix_cache_registry.register_kv([7, 8], block_hashes)
        ctx.prefix_cache_registry.register_mamba([7, 8], block_hashes)
        ctx.mamba_slot_allocator = types.SimpleNamespace()

        _m = DynamicInferenceContext._compute_prefix_match(
            ctx, req, prefill_chunk_length=211, record_mamba_match=True
        )
        matched_block_ids = _m.matched_block_ids
        num_blocks_from_pool = _m.num_blocks_from_pool
        already_allocated_blocks = _m.already_allocated_blocks
        overall_required_blocks = _m.overall_required_blocks
        prefix_skip_tokens = _m.prefix_skip_tokens
        effective_prefill_chunk_length = _m.effective_prefill_chunk_length

        assert matched_block_ids == [7]
        assert num_blocks_from_pool == 0
        assert already_allocated_blocks == 0
        assert overall_required_blocks == 1
        assert req._mamba_num_matched_blocks == 1
        assert prefix_skip_tokens == 0
        assert effective_prefill_chunk_length == 211

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize("materialize_only_last_token_logits", [True, False])
    @pytest.mark.parametrize("skip_prompt_log_probs", [True, False])
    @torch.inference_mode()
    def test_chunked_prefill_with_log_probs(
        self, materialize_only_last_token_logits: bool, skip_prompt_log_probs: bool
    ):
        """
        Test that chunked prefill correctly handles log probs across all branches
        of the log-prob accumulation logic.
        When materialize_only_last_token_logits=True, skip_prompt_log_probs must be True.
        """
        if materialize_only_last_token_logits and not skip_prompt_log_probs:
            with pytest.raises(AssertionError, match="only last token logits are materialized"):
                self._run_test(
                    num_requests=1,
                    min_prompt_length=1200,
                    max_prompt_length=1200,
                    num_tokens_to_generate=8,
                    materialize_only_last_token_logits=True,
                    return_log_probs=True,
                    skip_prompt_log_probs=False,
                    model_provider="gpt",
                    context_block_size_tokens=256,
                    context_max_tokens=1000,
                    enable_chunked_prefill=True,
                )
            return

        prompt_length = 1200
        num_tokens_to_generate = 8

        env = self._run_test(
            num_requests=1,
            min_prompt_length=prompt_length,
            max_prompt_length=prompt_length,
            num_tokens_to_generate=num_tokens_to_generate,
            materialize_only_last_token_logits=materialize_only_last_token_logits,
            return_log_probs=True,
            top_n_logprobs=3,
            skip_prompt_log_probs=skip_prompt_log_probs,
            model_provider="gpt",
            context_block_size_tokens=256,
            context_max_tokens=1000,
            enable_chunked_prefill=True,
        )

        # Validate results
        for request in env.requests:
            if request.status != Status.COMPLETED:
                continue

            # Validate generated log probs
            assert (
                request.generated_log_probs is not None
            ), f"Request {request.request_id}: generated_log_probs should not be None"
            assert len(request.generated_log_probs) == len(request.generated_tokens), (
                f"Request {request.request_id}: Expected {len(request.generated_tokens)} "
                f"generated log probs, got {len(request.generated_log_probs)}"
            )
            assert len(request.generated_top_n_logprobs) == len(request.generated_tokens)

            if skip_prompt_log_probs:
                assert request.prompt_log_probs is None or len(request.prompt_log_probs) == 0, (
                    f"Request {request.request_id}: prompt_log_probs should be empty when "
                    f"skip_prompt_log_probs=True, but got "
                    f"{len(request.prompt_log_probs) if request.prompt_log_probs else 0} items"
                )
                assert not request.prompt_top_n_logprobs
            else:
                assert len(request.prompt_log_probs) == prompt_length - 1, (
                    f"Request {request.request_id}: Expected {prompt_length - 1} "
                    f"prompt log probs, got {len(request.prompt_log_probs)}"
                )
                assert len(request.prompt_top_n_logprobs) == prompt_length - 1

            # Validate each generated log prob
            for i, log_prob in enumerate(request.generated_log_probs):
                assert not math.isnan(log_prob) and not math.isinf(log_prob), (
                    f"Request {request.request_id}, generated token {i}: "
                    f"log_prob {log_prob} is invalid"
                )
                assert -50.0 <= log_prob <= 0.0, (
                    f"Request {request.request_id}, generated token {i}: "
                    f"log_prob {log_prob} is out of expected range [-50.0, 0.0]"
                )

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    def test_chunked_prefill_log_probs_match_baseline(self):
        """
        Verify that chunked prefill computes the exact same prompt log probabilities
        as non-chunked prefill. This explicitly catches the bug where garbage
        sampled tokens corrupt the prompt log probabilities at chunk boundaries.
        """
        prompt_length = 512
        num_tokens_to_generate = 4

        def deterministic_mock_forward(input_ids, position_ids, attention_mask, *args, **kwargs):
            vocab_size = kwargs["vocab_size"]
            # Make selected logprobs strongly token-sensitive while remaining
            # independent of chunk shape. The old bf16 linspace collapsed most
            # within-row differences and could hide a wrong boundary token.
            token_logits = torch.arange(vocab_size, device=input_ids.device, dtype=torch.float32)
            position_scale = 1 + 0.01 * position_ids.to(torch.float32).unsqueeze(-1)
            return token_logits * position_scale

        def get_log_probs(chunked: bool, max_tokens: int):
            test_config = DynamicEngineTestConfig(
                num_requests=0,  # Added manually below
                num_tokens_to_generate=num_tokens_to_generate,
                materialize_only_last_token_logits=False,
                return_log_probs=True,
                skip_prompt_log_probs=False,
                model_provider="gpt",
                context_block_size_tokens=256,
                context_max_requests=1,
                context_max_tokens=max_tokens,
                max_sequence_length=1024,
                enable_chunked_prefill=chunked,
                use_cuda_graphs_for_non_decode_steps=False,
            )
            env = self._build_test_env(test_config)
            # Keep all top-N entries distinct so key-list equality also checks order.
            env.engine.controller.tokenizer.detokenize = lambda tokens, **kw: f"tok_{tokens[0]}"

            # Patch the mock forward to be deterministic
            model_instance = env.engine.controller.inference_wrapped_model.model
            model_instance.forward = partial(
                deterministic_mock_forward, vocab_size=test_config.vocab_size
            )

            # Keep every known prompt target distinct from the argmax token.
            req_tokens = torch.arange(prompt_length, device='cuda') % (test_config.vocab_size - 1)
            req = DynamicInferenceRequest(
                request_id=1,
                prompt_tokens=req_tokens,
                sampling_params=SamplingParams(
                    num_tokens_to_generate=num_tokens_to_generate,
                    top_k=1,
                    return_log_probs=True,
                    skip_prompt_log_probs=False,
                    top_n_logprobs=3,
                    termination_id=-1,
                ),
            )

            env.engine._add_request(req)

            # Drive the engine until the request finishes
            while env.engine.has_unfinished_requests():
                env.engine.step_modern()

            return req.prompt_log_probs, req.prompt_top_n_logprobs

        # Run non-chunked baseline (all 512 tokens in one pass)
        baseline_log_probs, baseline_top_n = get_log_probs(chunked=False, max_tokens=1000)

        # Run chunked (512 tokens split across 256-token boundaries)
        chunked_log_probs, chunked_top_n = get_log_probs(chunked=True, max_tokens=256)

        assert baseline_log_probs is not None, "Baseline prompt_log_probs is missing"
        assert chunked_log_probs is not None, "Chunked prompt_log_probs is missing"

        assert len(baseline_log_probs) == prompt_length - 1
        assert len(chunked_log_probs) == prompt_length - 1
        assert len(baseline_top_n) == prompt_length - 1
        assert len(chunked_top_n) == prompt_length - 1

        # Compare element-wise using math.isclose to handle minor floating point rounding
        for i, (base_lp, chunk_lp) in enumerate(zip(baseline_log_probs, chunked_log_probs)):
            assert math.isclose(base_lp, chunk_lp, rel_tol=1e-3, abs_tol=1e-3), (
                f"Log prob mismatch at prompt token index {i}: "
                f"Baseline={base_lp:.4f}, Chunked={chunk_lp:.4f}. "
                "This indicates log prob corruption at chunk boundaries!"
            )
        for baseline_row, chunked_row in zip(baseline_top_n, chunked_top_n):
            assert len(baseline_row) == len(chunked_row) == 3
            assert list(baseline_row.keys()) == list(chunked_row.keys())
            assert list(baseline_row.values()) == pytest.approx(list(chunked_row.values()))

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize("async_sched_mode", list(AsyncScheduleMode))
    @pytest.mark.parametrize("skip_prompt_log_probs", [True, False])
    @torch.inference_mode()
    def test_top_n_logprobs_dynamic(
        self, skip_prompt_log_probs: bool, async_sched_mode: AsyncScheduleMode
    ):
        """Test that top_n_logprobs are computed correctly in dynamic batching mode.

        Verifies:
        1. top_n_logprobs are returned for generated tokens
        2. skip_prompt_log_probs controls whether prompt top-n logprobs are skipped
        3. The top-n values are consistent with the selected token's log prob

        Args:
            skip_prompt_log_probs (bool): Whether to omit prompt top-n logprobs.
            async_sched_mode (AsyncScheduleMode): Scheduling mode under test.
        """
        # Build test environment with multiple requests of varying lengths
        test_config = DynamicEngineTestConfig(
            num_requests=4,
            min_prompt_length=4,
            max_prompt_length=12,
            num_tokens_to_generate=4,
            materialize_only_last_token_logits=False,
            async_sched_mode=async_sched_mode,
        )
        env = self._build_test_env(test_config)

        # Override detokenize to produce unique strings per token ID so the
        # top-n dict doesn't collapse all entries to a single key.
        env.engine.controller.tokenizer.detokenize = lambda tokens, **kw: f"tok_{tokens[0]}"

        # Create requests with top_n_logprobs enabled.
        # top_n must be >= top_k so the sampled token is guaranteed to appear
        # in the top-n dict for the consistency check below.
        top_n = 10
        requests_to_add = []
        for request in env.requests:
            # Update sampling params to include top_n_logprobs
            request.sampling_params = SamplingParams(
                num_tokens_to_generate=test_config.num_tokens_to_generate,
                termination_id=test_config.vocab_size - 1,
                return_log_probs=True,
                top_n_logprobs=top_n,
                skip_prompt_log_probs=skip_prompt_log_probs,
                top_k=10,  # Add some sampling randomness
            )
            requests_to_add.append(request)

        # Add requests and run inference
        for request in requests_to_add:
            env.engine._add_request(request)

        # Step engine until all requests are finished
        while env.engine.has_unfinished_requests():
            result = env.engine.step_modern()

        # Validate results
        for request in requests_to_add:
            assert request.status == Status.COMPLETED, f"Request {request.request_id} not completed"

            # Validate generated top-n logprobs
            assert hasattr(
                request, 'generated_top_n_logprobs'
            ), f"Request {request.request_id} missing generated_top_n_logprobs"
            assert (
                request.generated_top_n_logprobs is not None
            ), f"Request {request.request_id} has None generated_top_n_logprobs"
            assert len(request.generated_top_n_logprobs) == len(
                request.generated_tokens
            ), f"Request {request.request_id}: generated_top_n_logprobs length mismatch"

            # Validate each top-n dict
            for i, top_n_dict in enumerate(request.generated_top_n_logprobs):
                assert isinstance(
                    top_n_dict, dict
                ), f"Request {request.request_id}, token {i}: top_n_dict is not a dict"
                assert (
                    len(top_n_dict) <= top_n
                ), f"Request {request.request_id}, token {i}: too many top-n entries"
                assert (
                    len(top_n_dict) > 0
                ), f"Request {request.request_id}, token {i}: empty top-n dict"

            # Validate prompt top-n logprobs based on skip_prompt_log_probs flag
            if not skip_prompt_log_probs:
                assert hasattr(
                    request, 'prompt_top_n_logprobs'
                ), f"Request {request.request_id} missing prompt_top_n_logprobs"
                assert (
                    request.prompt_top_n_logprobs is not None
                ), f"Request {request.request_id} has None prompt_top_n_logprobs"
                # Prompt top-n should have N-1 entries (excluding first token)
                expected_prompt_top_n_len = len(request.prompt_tokens) - 1
                assert (
                    len(request.prompt_top_n_logprobs) == expected_prompt_top_n_len
                ), f"Request {request.request_id}: prompt_top_n_logprobs length {len(request.prompt_top_n_logprobs)} != expected {expected_prompt_top_n_len}"

                # Validate each prompt top-n dict
                for i, top_n_dict in enumerate(request.prompt_top_n_logprobs):
                    assert isinstance(
                        top_n_dict, dict
                    ), f"Request {request.request_id}, prompt token {i}: top_n_dict is not a dict"
                    assert (
                        len(top_n_dict) <= top_n
                    ), f"Request {request.request_id}, prompt token {i}: too many top-n entries"
                    assert (
                        len(top_n_dict) > 0
                    ), f"Request {request.request_id}, prompt token {i}: empty top-n dict"
            else:
                # When skip_prompt_log_probs is True, prompt_top_n_logprobs should be None or empty
                if hasattr(request, 'prompt_top_n_logprobs'):
                    assert (
                        request.prompt_top_n_logprobs is None
                        or len(request.prompt_top_n_logprobs) == 0
                    ), f"Request {request.request_id}: prompt_top_n_logprobs should be None or empty when skip_prompt_log_probs is True"

            # Validate consistency between log_probs and top_n_logprobs
            if hasattr(request, 'generated_log_probs') and request.generated_log_probs is not None:
                assert len(request.generated_log_probs) == len(
                    request.generated_top_n_logprobs
                ), f"Request {request.request_id}: generated_log_probs and generated_top_n_logprobs length mismatch"

                # Check that the selected token's log prob appears in the top-n
                for i, (log_prob, top_n_dict, token_id) in enumerate(
                    zip(
                        request.generated_log_probs,
                        request.generated_top_n_logprobs,
                        request.generated_tokens,
                    )
                ):
                    # Get the token string for this token_id
                    token_str = env.engine.controller.tokenizer.detokenize([token_id])
                    # The selected token should be in the top-n
                    assert (
                        token_str in top_n_dict
                    ), f"Request {request.request_id}, token {i}: selected token '{token_str}' not in top-n"
                    # The log prob should match (with some tolerance for floating point precision)
                    # Using 0.1 tolerance to account for FP16/BF16 precision in mixed precision training
                    assert (
                        abs(log_prob - top_n_dict[token_str]) < 0.1
                    ), f"Request {request.request_id}, token {i}: log_prob mismatch {log_prob} vs {top_n_dict[token_str]}"

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize("max_requests", [None, 4])
    @torch.inference_mode()
    def test_max_requests(self, max_requests: int | None):
        """Test max requests."""
        env = self._run_test(
            context_max_requests=max_requests, num_tokens_to_generate=16, num_gap_steps=1
        )
        context = env.engine.context
        if max_requests is None:
            assert context.max_requests == 816
        else:
            assert max_requests < len(env.requests), (
                f"Test is only useful if max_requests ({max_requests}) < "
                f"num_requests ({len(env.requests)})."
            )
            assert context.max_requests == 4

        assert all(request.status == Status.COMPLETED for request in env.requests)
        generated_token_count = sum(len(request.generated_tokens) for request in env.requests)
        max_concurrent_requests = min(context.max_requests, len(env.requests))
        minimum_generation_steps = (
            generated_token_count + max_concurrent_requests - 1
        ) // max_concurrent_requests
        assert context.step_count >= minimum_generation_steps
        assert context.kv_block_allocator.pool_size == 819

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize("static_kv_memory_pointers", [True, False])
    @pytest.mark.parametrize("kv_cache_management_mode", ["persist", "offload", "recompute"])
    @torch.inference_mode()
    def test_suspend_resume_cycle(self, kv_cache_management_mode, static_kv_memory_pointers):
        """Full suspend -> resume cycle with memory, data, and address checks."""
        needs_tms = static_kv_memory_pointers and kv_cache_management_mode != "persist"

        test_config = DynamicEngineTestConfig(
            kv_cache_management_mode=kv_cache_management_mode,
            static_kv_memory_pointers=static_kv_memory_pointers,
        )

        # Without TMS, these combos must assert on construction.
        if needs_tms and not HAVE_TORCH_MEMORY_SAVER:
            with pytest.raises(AssertionError, match="Static KV memory pointers"):
                self._build_test_env(test_config)
            return

        env = self._build_test_env(test_config)
        engine = env.engine
        context = engine.context

        assert engine.state != EngineState.SUSPENDED
        assert context.is_tensor_state_allocated

        deallocates = kv_cache_management_mode != "persist"
        uses_tms = context._uses_torch_memory_saver
        preserves_data = kv_cache_management_mode != "recompute"

        # Write a deterministic pattern for data integrity check.
        if preserves_data:
            context.memory_buffer.copy_(torch.randn_like(context.memory_buffer))
            expected = context.memory_buffer.clone()

        addr_before = context.memory_buffer.data_ptr()

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        mem_before = torch.cuda.memory_allocated()
        if uses_tms:
            phys_mem_before = torch.cuda.mem_get_info()[0]

        # Suspend.
        engine.suspend()
        assert engine.state == EngineState.SUSPENDED
        assert not context.is_tensor_state_allocated

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        mem_suspended = torch.cuda.memory_allocated()
        if uses_tms:
            phys_mem_suspended = torch.cuda.mem_get_info()[0]

        if deallocates and not uses_tms:
            assert mem_suspended < mem_before, (
                f"GPU memory should decrease after suspend "
                f"(mode={kv_cache_management_mode}). "
                f"Before: {mem_before}, After: {mem_suspended}"
            )
        else:
            assert mem_suspended == mem_before, (
                f"Memory should not change on suspend. "
                f"Before: {mem_before}, Suspended: {mem_suspended}"
            )

        if uses_tms:
            assert phys_mem_suspended > phys_mem_before, (
                f"torch_memory_saver should free physical GPU memory after suspend. "
                f"Before: {phys_mem_before}, After: {phys_mem_suspended}"
            )

        # Resume.
        engine.resume()
        assert engine.state != EngineState.SUSPENDED
        assert context.is_tensor_state_allocated

        if deallocates and not uses_tms:
            torch.cuda.synchronize()
            mem_resumed = torch.cuda.memory_allocated()
            assert mem_resumed > mem_suspended, (
                f"GPU memory should increase after resume. "
                f"Suspended: {mem_suspended}, Resumed: {mem_resumed}"
            )

        if uses_tms:
            torch.cuda.synchronize()
            phys_mem_resumed = torch.cuda.mem_get_info()[0]
            assert phys_mem_resumed < phys_mem_suspended, (
                f"torch_memory_saver should re-allocate physical GPU memory after resume. "
                f"Suspended: {phys_mem_suspended}, Resumed: {phys_mem_resumed}"
            )

        # Data integrity.
        if preserves_data:
            torch.testing.assert_close(
                context.memory_buffer,
                expected,
                msg="memory_buffer data must be identical after suspend/resume",
            )

        # Address stability when CUDA graphs persist.
        if static_kv_memory_pointers:
            addr_after = context.memory_buffer.data_ptr()
            assert addr_before == addr_after, (
                f"Tensor address must be stable when static_kv_memory_pointers is set. "
                f"Before: {addr_before:#x}, After: {addr_after:#x}"
            )

        if kv_cache_management_mode == "recompute":
            allocator = context.kv_block_allocator
            next_block_id = allocator.block_bag[allocator.pool_avail - 1].item()
            context.memory_buffer[1, :, next_block_id] = float("nan")
            context.add_request(env.requests[0])
            assert context.request_last_kv_block_id[0].item() == next_block_id
            # The publish ahead of the first forward zeroes the newly acquired page.
            context.transfer_bookkeeping_to_gpu()
            assert torch.count_nonzero(context.memory_buffer[1, :, next_block_id]) == 0

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize("kv_cache_management_mode", ["recompute", "persist"])
    @torch.inference_mode()
    def test_abort_while_suspended_keeps_generated_tokens(self, kv_cache_management_mode):
        """An abort that reaches a suspended engine is acknowledged at once and finishes
        the request, after resume, with exactly the tokens it had generated.

        A RECOMPUTE suspend without static KV pointers deletes the context's request
        tensors, so the abort handler must not read them; PERSIST keeps its rows, and
        the handler marks the request finished there.
        """
        env = self._build_test_env(
            DynamicEngineTestConfig(
                num_requests=0,
                kv_cache_management_mode=kv_cache_management_mode,
                static_kv_memory_pointers=False,
            )
        )
        engine = env.engine

        # Scheduling needs no real logits.
        def mock_forward(*args, **kwargs):
            tokens = kwargs.get("tokens", args[0] if args else kwargs.get("input_ids"))
            logits = torch.zeros(
                *tokens.shape, env.config.vocab_size, device=tokens.device, dtype=torch.bfloat16
            )
            if env.config.materialize_only_last_token_logits:
                logits = engine.context.last_token_logits(logits).unsqueeze(0)
            return logits

        engine.controller.inference_wrapped_model.model.forward = mock_forward

        engine._add_request(
            DynamicInferenceRequest(
                request_id=0,
                prompt_tokens=torch.arange(
                    1, 9, dtype=torch.int64, device=torch.cuda.current_device()
                ),
                sampling_params=SamplingParams(num_tokens_to_generate=8, termination_id=-1),
            )
        )
        # Generate 3 of the 8 tokens. Async scheduling's first step only launches a forward.
        for _ in range(6):
            if len(engine.get_request(0).generated_tokens) == 3:
                break
            assert engine.step_modern()["finished_requests"] == []
        generated = list(engine.get_request(0).generated_tokens)
        assert len(generated) == 3

        engine.suspend()
        assert not engine.context.is_tensor_state_allocated

        # The abort arrives through the coordinator socket, as a client cancellation does.
        engine.use_coordinator = True
        engine.is_mp_coordinator = True
        engine.socket_for_receiving_requests = mock.Mock()
        engine.socket_for_receiving_requests.recv_multipart.side_effect = [
            [msgpack.packb([Headers.ABORT_REQUEST.value, 0], use_bin_type=True)],
            dynamic_engine_coordinator.zmq.Again,
        ]
        engine.model_parallel_publisher_socket = mock.Mock()
        assert engine.schedule_requests() == 1

        # The coordinator learns that the abort is safe to finalize.
        engine.socket_for_receiving_requests.send.assert_called_once_with(
            msgpack.packb([Headers.REQUEST_ABORTED.value, 0, True], use_bin_type=True)
        )
        # PERSIST keeps the request's row, so the abort must also mark it finished there.
        if kv_cache_management_mode != "recompute":
            context = engine.context
            assert context.get_active_request_count() == 1
            assert (
                context.get_active_sequence_lengths() >= context.get_max_sequence_lengths()
            ).all()

        # No coordinator loop drives this engine, and suspend and resume update its
        # state themselves only without a coordinator.
        engine.use_coordinator = False
        engine.resume()
        finished = []
        for _ in range(10):
            if not engine.has_unfinished_requests():
                break
            finished.extend(engine.step_modern()["finished_requests"])
        assert not engine.has_unfinished_requests()
        (request,) = finished
        assert request.status == Status.COMPLETED
        assert request.generated_tokens == generated

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    def test_gc_mode_releases_deferred_garbage_on_suspend(self):
        """Full collections stay off while the engine serves; cyclic garbage that outlived the
        young generations, including its CUDA memory, is released by suspend."""
        thresholds = gc.get_threshold()
        deferred = (*thresholds[:2], DeferredFullGC.DEFERRED_THRESHOLD)
        try:
            env = self._build_test_env(DynamicEngineTestConfig(gc_mode="defer_full"))
            engine = env.engine
            assert gc.get_threshold() == deferred

            for request in env.requests:
                engine._add_request(request)
            while engine.has_unfinished_requests():
                self._run_step(env)
            assert all(request.status == Status.COMPLETED for request in env.requests)
            assert gc.get_threshold() == deferred

            # A CUDA tensor in a reference cycle that a young collection has promoted: only a
            # full collection reclaims it.
            cycle = [torch.ones(1 << 20, device="cuda")]
            cycle_bytes = cycle[0].untyped_storage().nbytes()
            cycle_tensor = weakref.ref(cycle[0])
            cycle.append(cycle)
            gc.collect(1)
            del cycle

            allocated = torch.cuda.memory_allocated()
            engine.suspend()
            assert cycle_tensor() is None
            assert allocated - torch.cuda.memory_allocated() >= cycle_bytes
            assert gc.get_threshold() == thresholds

            engine.resume()
            assert gc.get_threshold() == deferred
        finally:
            DeferredFullGC.unset_active()

    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize("use_checkpoint", [False, True], ids=["persist", "recompute"])
    @torch.inference_mode()
    def test_staleness_tracking(self, use_checkpoint):
        """Test that training-iteration stamps are correctly tracked.
        The use_checkpoint parameter simulates the behavior of different kv_cache_management_mode.
        """
        PROMPT_LEN = 8
        NUM_TOKENS = 8

        test_config = DynamicEngineTestConfig(
            num_requests=0,
            min_prompt_length=PROMPT_LEN,
            max_prompt_length=PROMPT_LEN,
            num_tokens_to_generate=NUM_TOKENS,
        )
        env = self._build_test_env(test_config)
        engine = env.engine

        for i in range(2):
            prompt_tokens = torch.randint(
                0,
                test_config.vocab_size - 1,
                (PROMPT_LEN,),
                dtype=torch.int64,
                device=torch.cuda.current_device(),
            )
            engine._add_request(
                DynamicInferenceRequest(
                    request_id=i,
                    prompt_tokens=prompt_tokens,
                    sampling_params=SamplingParams(
                        num_tokens_to_generate=NUM_TOKENS, termination_id=-1
                    ),
                )
            )

        def set_epoch(epoch):
            """Simulate receiving a SET_GENERATION_EPOCH signal."""
            engine._generation_epoch = epoch
            for entry in engine.requests.values():
                request = entry.record[-1]
                total = len(request.prompt_tokens) + len(request.generated_tokens)
                if total > 0:
                    boundary = (total - 1, epoch)
                    if request.policy_epoch is None:
                        request.policy_epoch = [(0, epoch)]
                    else:
                        request.policy_epoch.append(boundary)
                    if request.kv_cache_epoch is None:
                        request.kv_cache_epoch = [(0, epoch)]
                    else:
                        request.kv_cache_epoch.append(boundary)

        def capture_epoch_boundaries(epoch):
            """Capture the expected boundary at the instant an epoch is changed."""
            return {
                request_id: (
                    len(entry.record[-1].prompt_tokens)
                    + len(entry.record[-1].generated_tokens)
                    - 1,
                    epoch,
                )
                for request_id, entry in engine.requests.items()
            }

        # Steps without a generation epoch set — no stamps.
        engine.step_modern()
        for entry in engine.requests.values():
            assert entry.record[-1].policy_epoch is None
            assert entry.record[-1].kv_cache_epoch is None

        # Generation epoch 0: stamps all active requests at their current length.
        set_epoch(0)
        for _ in range(2):
            engine.step_modern()

        for entry in engine.requests.values():
            ps = entry.record[-1].policy_epoch
            ks = entry.record[-1].kv_cache_epoch
            assert ps == ks == [(0, 0)]

        # Generation epoch 1: boundary at current length, before next step.
        epoch_1_boundaries = capture_epoch_boundaries(1)
        set_epoch(1)
        for _ in range(3):
            engine.step_modern()

        for request_id, entry in engine.requests.items():
            ps = entry.record[-1].policy_epoch
            ks = entry.record[-1].kv_cache_epoch
            assert ps == ks == [(0, 0), epoch_1_boundaries[request_id]]

        # Simulate RECOMPUTE — checkpoint clears kv_cache so the engine's
        # stamping logic will recreate it fresh on the next epoch signal.
        if use_checkpoint:
            for entry in engine.requests.values():
                old_req = entry.record[-1]
                event_add_engine = old_req.event_add_engine
                entry.record.checkpoint()
                # Prevent TTFT crash due to missing _add_request in test.
                entry.record[-1].event_add_engine = event_add_engine

            for entry in engine.requests.values():
                assert entry.record[-1].kv_cache_epoch is None

        # Generation epoch 2: stamp then generate remaining tokens.
        epoch_2_boundaries = capture_epoch_boundaries(2)
        set_epoch(2)

        finished_requests = []
        while engine.has_unfinished_requests():
            result = engine.step_modern()
            finished_requests.extend(result["finished_requests"])

        for finished_request in finished_requests:
            expected_policy_epoch = [
                (0, 0),
                epoch_1_boundaries[finished_request.request_id],
                epoch_2_boundaries[finished_request.request_id],
            ]
            assert finished_request.policy_epoch == expected_policy_epoch

            if use_checkpoint:
                # KV cache was cleared by checkpoint; stamping logic recreated it at epoch 2.
                assert finished_request.kv_cache_epoch == [(0, 2)]
            else:
                assert finished_request.kv_cache_epoch == expected_policy_epoch

        # Verify checkpoint clears kv_cache_epoch and preserves policy.
        finished_request = finished_requests[0]
        record = DynamicInferenceRequestRecord.from_request(finished_request)
        record.checkpoint()
        expected_policy_epoch = [
            (0, 0),
            epoch_1_boundaries[finished_request.request_id],
            epoch_2_boundaries[finished_request.request_id],
        ]
        assert record[-1].policy_epoch == expected_policy_epoch
        assert record[-1].kv_cache_epoch is None

    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    def test_streamed_partials_follow_generation_epoch_messages(self):
        """Epoch control messages stamp live requests, and streamed partials follow them."""
        PROMPT_LEN = 8
        NUM_TOKENS = 8

        test_config = DynamicEngineTestConfig(
            num_requests=0,
            min_prompt_length=PROMPT_LEN,
            max_prompt_length=PROMPT_LEN,
            num_tokens_to_generate=NUM_TOKENS,
        )
        env = self._build_test_env(test_config)
        engine = env.engine
        engine.use_coordinator = True
        engine.is_mp_coordinator = True
        engine.socket_for_receiving_requests = mock.MagicMock()
        engine.model_parallel_publisher_socket = mock.MagicMock()
        streaming_history = {0: [], 1: []}
        partial_epochs = Counter()
        current_epoch = [None]

        for i in range(2):
            prompt_tokens = torch.randint(
                0,
                test_config.vocab_size - 1,
                (PROMPT_LEN,),
                dtype=torch.int64,
                device=torch.cuda.current_device(),
            )
            engine._add_request(
                DynamicInferenceRequest(
                    request_id=i,
                    prompt_tokens=prompt_tokens,
                    sampling_params=SamplingParams(
                        num_tokens_to_generate=NUM_TOKENS,
                        termination_id=-1,
                        streaming=True,
                        streaming_interval=1,
                    ),
                )
            )

        def step_and_capture():
            sent = len(engine.socket_for_receiving_requests.send_multipart.call_args_list)
            result = engine.step_modern()
            calls = engine.socket_for_receiving_requests.send_multipart.call_args_list
            for call in calls[sent:]:
                frames = call.args[0]
                if msgpack.unpackb(frames[0], raw=False)[0] != Headers.ENGINE_REPLY_PARTIAL.value:
                    continue
                for frame in frames[1:]:
                    partial = msgpack.unpackb(frame, raw=False)
                    request_id = partial["request_id"]
                    assert request_id in engine.requests
                    request = engine.get_request(request_id)
                    if current_epoch[0] is not None:
                        assert request.policy_epoch[-1][1] == current_epoch[0]
                        partial_epochs[(request_id, current_epoch[0])] += 1
                    streaming_history[request_id].extend(partial["new_tokens"])
            return result

        def set_epoch(epoch):
            """Deliver the production epoch control message to the scheduler."""
            message = [
                msgpack.packb([Headers.SET_GENERATION_EPOCH.value, epoch], use_bin_type=True)
            ]
            engine.socket_for_receiving_requests.recv_multipart.side_effect = [
                message,
                dynamic_engine_coordinator.zmq.Again,
            ]
            assert engine.schedule_requests() == 1
            assert engine._generation_epoch == epoch
            current_epoch[0] = epoch

        step_and_capture()
        finished_requests = []
        for epoch, steps in ((0, 2), (1, 3), (2, None)):
            set_epoch(epoch)
            while steps is None or steps > 0:
                if not engine.has_unfinished_requests():
                    break
                finished_requests.extend(step_and_capture()["finished_requests"])
                steps = None if steps is None else steps - 1

        assert set(partial_epochs) == {
            (request_id, epoch) for request_id in streaming_history for epoch in (0, 1, 2)
        }
        assert len(finished_requests) == 2
        for finished_request in finished_requests:
            assert [epoch for _, epoch in finished_request.policy_epoch] == [0, 1, 2]
            history = streaming_history[finished_request.request_id]
            assert history == finished_request.generated_tokens[: len(history)]
            assert len(history) < len(finished_request.generated_tokens)

    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    def test_local_metadata_ledger_gated_by_engine_enable(self):
        """Only ledger-enabled engines (RL training) index finished requests."""
        PROMPT_LEN = 8
        NUM_TOKENS = 4

        test_config = DynamicEngineTestConfig(
            num_requests=0,
            min_prompt_length=PROMPT_LEN,
            max_prompt_length=PROMPT_LEN,
            num_tokens_to_generate=NUM_TOKENS,
        )
        env = self._build_test_env(test_config)
        engine = env.engine
        engine._generation_epoch = 3  # RL mode: requests are epoch-stamped
        # Take the coordinator reply path so finished requests flow through the
        # inline ledger indexing in the reply block (socket mocked out).
        engine.use_coordinator = True
        engine.is_mp_coordinator = True
        engine.socket_for_receiving_requests = mock.MagicMock()

        def run_request(request_id):
            prompt_tokens = torch.full(
                (PROMPT_LEN,), request_id + 1, dtype=torch.int64, device=torch.cuda.current_device()
            )
            engine._add_request(
                DynamicInferenceRequest(
                    request_id=request_id,
                    prompt_tokens=prompt_tokens,
                    sampling_params=SamplingParams(
                        num_tokens_to_generate=NUM_TOKENS, termination_id=-1
                    ),
                )
            )
            finished_requests = []
            while engine.has_unfinished_requests():
                result = engine.step_modern()
                finished_requests.extend(result["finished_requests"])
            return finished_requests

        # Default (plain serving): nothing is indexed, nothing accumulates.
        finished_requests = run_request(0)
        assert len(finished_requests) == 1
        assert engine.local_metadata_ledger == {}

        # RL launch (MegatronLocal.launch) enables the ledger: every finished
        # request is indexed, no per-request tagging involved.
        engine.local_metadata_ledger_enabled = True
        finished_requests = run_request(1)
        assert len(finished_requests) == 1

        # The ledger keys by the request's engine-minted uid — the same string the
        # endpoints return as the OpenAI response id.
        finished_request = finished_requests[0]
        ledger = engine.local_metadata_ledger
        assert list(ledger.keys()) == [finished_request.uid]
        assert ledger[finished_request.uid].policy_epoch == [(0, 3)]

    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    def test_payload_offload_mode(self):
        """With a stager attached, a finished request's per-token payload is staged, keyed by
        the response uid, and dropped from the reply sent to the coordinator."""
        PROMPT_LEN = 8
        NUM_TOKENS = 4

        test_config = DynamicEngineTestConfig(
            num_requests=0,
            min_prompt_length=PROMPT_LEN,
            max_prompt_length=PROMPT_LEN,
            num_tokens_to_generate=NUM_TOKENS,
        )
        env = self._build_test_env(test_config)
        engine = env.engine
        engine.use_coordinator = True
        engine.is_mp_coordinator = True
        engine.socket_for_receiving_requests = mock.MagicMock()
        engine.payload_stager = _RecordingStager()

        engine._add_request(
            DynamicInferenceRequest(
                request_id=0,
                prompt_tokens=torch.ones(
                    PROMPT_LEN, dtype=torch.int64, device=torch.cuda.current_device()
                ),
                # The RL client shape: return_log_probs is the compute trigger;
                # under offload the values are staged, not sent.
                sampling_params=SamplingParams(
                    num_tokens_to_generate=NUM_TOKENS,
                    termination_id=-1,
                    return_log_probs=True,
                    skip_prompt_log_probs=True,
                ),
            )
        )
        finished_requests = []
        while engine.has_unfinished_requests():
            finished_requests.extend(engine.step_modern()["finished_requests"])
        # Staging runs in a task off the engine loop; step_modern() only runs the loop
        # during a step, so wait for the staged reply as shutdown() would.
        engine._run_coroutine_sync(engine._drain_staging_tasks())
        finished = finished_requests[0]

        # The staged payload is the exact per-token data of the request, keyed by its uid.
        ((uid, payload),) = engine.payload_stager.staged
        assert uid == finished.uid
        assert payload.prompt_tokens.tolist() == finished.prompt_tokens.tolist()
        assert payload.generated_token_ids == list(finished.generated_tokens)
        assert len(payload.generated_log_probs) == len(payload.generated_token_ids)

        # The reply drops the staged payload and marks the takeover; token ids stay.
        engine.socket_for_receiving_requests.send_multipart.assert_called_once()
        frames = engine.socket_for_receiving_requests.send_multipart.call_args.args[0]
        header, _ = msgpack.unpackb(frames[0], raw=False)
        wire = msgpack.unpackb(frames[1], raw=False)
        assert header == Headers.ENGINE_REPLY.value
        assert wire["uid"] == finished.uid and wire["payload_offloaded"] is True
        assert wire["generated_log_probs"] is None and wire["routing_indices"] is None
        assert wire["generated_tokens"] == list(finished.generated_tokens)

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    @pytest.mark.parametrize("sampling_backend", ["torch", "flashinfer"])
    @pytest.mark.parametrize("materialize_only_last_token_logits", [True, False])
    def test_speculative_decoding_with_early_termination(
        self, materialize_only_last_token_logits, sampling_backend
    ):
        """Test that speculative decoding handles premature request termination safely
        (e.g. hitting max_sequence_length mid-speculative-batch)."""
        if sampling_backend == "flashinfer":
            pytest.importorskip("flashinfer")

        # Set max_sequence_length tight so it terminates during a speculative step
        test_config = DynamicEngineTestConfig(
            num_requests=1,
            min_prompt_length=4,
            max_prompt_length=4,
            num_tokens_to_generate=3,  # Prompt (4) + Gen (3) = 7
            max_sequence_length=7,  # Will force termination after 3 tokens
            model_provider="gpt",
            num_speculative_tokens=3,
            materialize_only_last_token_logits=materialize_only_last_token_logits,
            sampling_backend=sampling_backend,
        )

        env = self._build_test_env(test_config)
        unwrapped_model = env.engine.controller.inference_wrapped_model.model

        # Mock forward to return deterministic data so speculative tokens are always accepted
        hidden_size = unwrapped_model.config.hidden_size

        def mock_mtp_forward(*args, **kwargs):
            tokens = kwargs.get("tokens", args[0] if args else kwargs.get("input_ids"))

            base_logits = torch.zeros(
                tokens.size(0),
                tokens.size(1),
                test_config.vocab_size,
                device=tokens.device,
                dtype=torch.bfloat16,
            )
            base_logits[:, :, 0] = 100.0  # High probability for token 0

            # Cache hidden states for serial MTP computation
            env.engine.context.mtp_decoder_hidden_states = torch.zeros(
                tokens.size(1), 1, hidden_size, device=tokens.device, dtype=torch.bfloat16
            )
            if test_config.materialize_only_last_token_logits:
                base_logits = env.engine.context.last_token_logits(base_logits).unsqueeze(0)
            return base_logits

        def mock_compute_mtp_single_step(
            hidden_states, next_token_ids, position_ids, depth=None, eager=False, cache_key=None
        ):
            n = hidden_states.size(0)
            logits = torch.zeros(
                n, 1, test_config.vocab_size, device=hidden_states.device, dtype=torch.bfloat16
            )
            logits[:, :, 0] = 100.0  # High probability for token 0
            return hidden_states, logits

        unwrapped_model.forward = mock_mtp_forward
        unwrapped_model.compute_mtp_single_step = mock_compute_mtp_single_step

        env.engine._add_request(env.requests[0])

        # Step engine until finished naturally
        # This allows the bookkeeping logic to gracefully truncate the
        # speculative tokens to the max_sequence_length boundary.
        while env.engine.has_unfinished_requests():
            env.engine.step_modern()

        assert env.requests[0].status == Status.COMPLETED

        # It should trim the output to the max_sequence_length boundary
        # Prompt was 4, Max was 7, so it should have generated exactly 3 tokens.
        assert len(env.requests[0].generated_tokens) == 3

        # Validate the engine's tracking state is clean
        assert env.engine.context.active_token_count == 0
        assert env.engine.context.total_request_count == 0

    @pytest.mark.internal
    @torch.inference_mode()
    @pytest.mark.parametrize("sampling_backend", ["torch", "flashinfer"])
    @pytest.mark.parametrize("materialize_only_last_token_logits", [True, False])
    def test_speculative_block_boundary_crossing(
        self, materialize_only_last_token_logits, sampling_backend
    ):
        """Test to verify KV cache block boundary crossing logic.

        When a request fills exactly one block and speculative decoding generates
        multiple tokens, the first new token shouldn't incorrectly overwrite the old block.
        """
        if sampling_backend == "flashinfer":
            pytest.importorskip("flashinfer")
        test_config = DynamicEngineTestConfig(
            num_requests=1,
            min_prompt_length=256,
            max_prompt_length=256,
            num_tokens_to_generate=3,
            num_speculative_tokens=2,
            context_block_size_tokens=256,  # Exactly matches prompt length
            context_max_requests=16,
            model_provider="gpt",
            materialize_only_last_token_logits=materialize_only_last_token_logits,
            use_fixed_output_lengths=True,
            sampling_backend=sampling_backend,
        )
        env = self._build_test_env(test_config)

        req = env.requests[0]
        req.sampling_params.num_tokens_to_generate = 3
        env.engine._add_request(req)

        # Async scheduling primes the prefill forward on the first call, then
        # consumes it and prepares the first speculative decode on the second.
        env.engine.step_modern()
        env.engine.step_modern()

        context = env.engine.context

        # The request has 2 blocks allocated now (1 for prompt, 1 for the new 3 tokens)
        assigned_blocks = context.request_to_kv_block_ids[0]
        second_block = assigned_blocks[1].item()

        # The active_token_count for the next step should be 3
        assert context.active_token_count == 3

        # Check which blocks the 3 new tokens are assigned to.
        # Because the prompt exactly filled the first block, ALL 3 new tokens
        # MUST go to the second block.
        token_blocks = context.token_to_block_idx[: context.active_token_count].tolist()

        assert token_blocks == [second_block, second_block, second_block], (
            f"Expected all new tokens to go to block {second_block}, but got {token_blocks}. "
            f"The prompt exactly filled block {assigned_blocks[0].item()}, so every speculative "
            f"token crosses into the block prefill reserved for them."
        )

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    @pytest.mark.parametrize("sampling_backend", ["torch", "flashinfer"])
    @pytest.mark.parametrize("materialize_only_last_token_logits", [True, False])
    def test_speculative_stop_word_hit(self, materialize_only_last_token_logits, sampling_backend):
        """Test that if an accepted speculative token completes a stop word,
        the request correctly triggers the stop logic without crashing."""
        if sampling_backend == "flashinfer":
            pytest.importorskip("flashinfer")

        test_config = DynamicEngineTestConfig(
            num_requests=0,  # We will manually add our request cleanly
            min_prompt_length=4,
            max_prompt_length=4,
            num_tokens_to_generate=10,
            num_speculative_tokens=2,
            materialize_only_last_token_logits=materialize_only_last_token_logits,
            model_provider="gpt",
            sampling_backend=sampling_backend,
        )
        env = self._build_test_env(test_config)

        unwrapped_model = env.engine.controller.inference_wrapped_model.model
        hidden_size = unwrapped_model.config.hidden_size

        # Mock forward to deterministically output an ascending sequence (1->2->3...)
        def mock_deterministic_forward(*args, **kwargs):
            tokens = kwargs.get("tokens", args[0] if args else kwargs.get("input_ids"))
            b, s = tokens.shape

            base_logits = torch.zeros(
                b, s, test_config.vocab_size, device=tokens.device, dtype=torch.bfloat16
            )
            next_toks = (tokens + 1).clamp(max=test_config.vocab_size - 1)
            base_logits.scatter_(2, next_toks.unsqueeze(-1), 100.0)

            # Cache hidden states for serial MTP computation
            env.engine.context.mtp_decoder_hidden_states = torch.zeros(
                s, 1, hidden_size, device=tokens.device, dtype=torch.bfloat16
            )
            if test_config.materialize_only_last_token_logits:
                base_logits = env.engine.context.last_token_logits(base_logits).unsqueeze(0)
            return base_logits

        def mock_compute_mtp_single_step(
            hidden_states, next_token_ids, position_ids, depth=None, eager=False, cache_key=None
        ):
            n = hidden_states.size(0)
            # Predict next_token_ids + 1 (continuing the ascending sequence)
            pred_toks = (next_token_ids + 1).clamp(max=test_config.vocab_size - 1)
            logits = torch.zeros(
                n, 1, test_config.vocab_size, device=hidden_states.device, dtype=torch.bfloat16
            )
            logits.scatter_(2, pred_toks.transpose(0, 1).unsqueeze(-1), 100.0)
            return hidden_states, logits

        unwrapped_model.forward = mock_deterministic_forward
        unwrapped_model.compute_mtp_single_step = mock_compute_mtp_single_step

        # Add the request formally to ensure all internal state tensors align
        env.engine.add_request(
            request_id=0,
            prompt=torch.tensor([1, 2, 3, 4], device='cuda'),
            sampling_params=SamplingParams(
                num_tokens_to_generate=10, termination_id=99, detokenize_stop_sequence=True
            ),
        )

        # Inject the parsed stop word IDs
        tracked_req = env.engine.get_request(0)
        tracked_req.stop_word_ids = [[8, 9]]  # The sequence will generate 5, 6, 7, 8, 9, ...

        finished_requests = []
        while env.engine.has_unfinished_requests():
            res = env.engine.step_modern()
            finished_requests.extend(res["finished_requests"])

        # Retrieve the finalized request from the engine's output
        finished_req = finished_requests[0]

        assert finished_req.status == Status.COMPLETED
        # Since num_tokens_to_generate=10, output should stop early at ~7 tokens
        assert len(finished_req.generated_tokens) < 10
        # Verify the stop word was actually generated and caused the termination
        token_pairs = [
            finished_req.generated_tokens[i : i + 2]
            for i in range(len(finished_req.generated_tokens) - 1)
        ]
        assert [8, 9] in token_pairs

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    @pytest.mark.parametrize("sampling_backend", ["torch", "flashinfer"])
    @pytest.mark.parametrize("materialize_only_last_token_logits", [True, False])
    def test_speculative_long_stop_word_hit(
        self, materialize_only_last_token_logits, sampling_backend
    ):
        """Test that if an accepted speculative token completes a long stop word
        (length > num_speculative_tokens), it is correctly detected."""
        if sampling_backend == "flashinfer":
            pytest.importorskip("flashinfer")

        test_config = DynamicEngineTestConfig(
            num_requests=0,
            min_prompt_length=4,
            max_prompt_length=4,
            num_tokens_to_generate=10,
            num_speculative_tokens=2,
            materialize_only_last_token_logits=materialize_only_last_token_logits,
            model_provider="gpt",
            sampling_backend=sampling_backend,
        )
        env = self._build_test_env(test_config)

        unwrapped_model = env.engine.controller.inference_wrapped_model.model
        hidden_size = unwrapped_model.config.hidden_size

        # Mock forward to deterministically output an ascending sequence
        def mock_deterministic_forward(*args, **kwargs):
            tokens = kwargs.get("tokens", args[0] if args else kwargs.get("input_ids"))
            b, s = tokens.shape

            base_logits = torch.zeros(
                b, s, test_config.vocab_size, device=tokens.device, dtype=torch.bfloat16
            )
            next_toks = (tokens + 1).clamp(max=test_config.vocab_size - 1)
            base_logits.scatter_(2, next_toks.unsqueeze(-1), 100.0)

            # Cache hidden states for serial MTP computation
            env.engine.context.mtp_decoder_hidden_states = torch.zeros(
                s, 1, hidden_size, device=tokens.device, dtype=torch.bfloat16
            )
            if test_config.materialize_only_last_token_logits:
                base_logits = env.engine.context.last_token_logits(base_logits).unsqueeze(0)
            return base_logits

        def mock_compute_mtp_single_step(
            hidden_states, next_token_ids, position_ids, depth=None, eager=False, cache_key=None
        ):
            n = hidden_states.size(0)
            # Predict next_token_ids + 1 (continuing the ascending sequence)
            pred_toks = (next_token_ids + 1).clamp(max=test_config.vocab_size - 1)
            logits = torch.zeros(
                n, 1, test_config.vocab_size, device=hidden_states.device, dtype=torch.bfloat16
            )
            logits.scatter_(2, pred_toks.transpose(0, 1).unsqueeze(-1), 100.0)
            return hidden_states, logits

        unwrapped_model.forward = mock_deterministic_forward
        unwrapped_model.compute_mtp_single_step = mock_compute_mtp_single_step

        env.engine.add_request(
            request_id=0,
            prompt=torch.tensor([1, 2, 3, 4], device='cuda'),
            sampling_params=SamplingParams(
                num_tokens_to_generate=10, termination_id=99, detokenize_stop_sequence=True
            ),
        )

        # Stop word length 3 > num_speculative_tokens (2)
        tracked_req = env.engine.get_request(0)
        tracked_req.stop_word_ids = [[7, 8, 9]]

        finished_requests = []
        while env.engine.has_unfinished_requests():
            res = env.engine.step_modern()
            finished_requests.extend(res["finished_requests"])

        finished_req = finished_requests[0]

        assert finished_req.status == Status.COMPLETED
        assert len(finished_req.generated_tokens) < 10
        token_triplets = [
            finished_req.generated_tokens[i : i + 3]
            for i in range(len(finished_req.generated_tokens) - 2)
        ]
        assert [7, 8, 9] in token_triplets
        # A stop sequence longer than the draft depth can reach back past the step that
        # triggered it, removing tokens earlier `acceptance_step_lengths` entries counted. The
        # list must still sum to the output length, or a client reconstructing acceptance from
        # it reads more tokens than were emitted.
        assert sum(finished_req.acceptance_step_lengths) == len(finished_req.generated_tokens), (
            f"acceptance_step_lengths {finished_req.acceptance_step_lengths} sums to "
            f"{sum(finished_req.acceptance_step_lengths)} but the request emitted "
            f"{len(finished_req.generated_tokens)} tokens"
        )

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    @pytest.mark.parametrize("sampling_backend", ["torch", "flashinfer"])
    @pytest.mark.parametrize("materialize_only_last_token_logits", [True, False])
    def test_speculative_stop_word_truncates_trailing_tokens(
        self, materialize_only_last_token_logits, sampling_backend
    ):
        """Test that when a stop word lands in the middle of speculative tokens,
        the extra tokens generated after the stop word are removed.

        With num_speculative_tokens=2, each step produces up to 3 tokens
        (1 base + 2 speculative). If the stop word is [6] and the engine
        generates [5, 6, 7] in one step, token 7 must be truncated so the
        output ends with the stop word [6]."""
        if sampling_backend == "flashinfer":
            pytest.importorskip("flashinfer")

        test_config = DynamicEngineTestConfig(
            num_requests=0,
            min_prompt_length=4,
            max_prompt_length=4,
            num_tokens_to_generate=10,
            num_speculative_tokens=2,
            materialize_only_last_token_logits=materialize_only_last_token_logits,
            model_provider="gpt",
            sampling_backend=sampling_backend,
        )
        env = self._build_test_env(test_config)

        unwrapped_model = env.engine.controller.inference_wrapped_model.model
        hidden_size = unwrapped_model.config.hidden_size

        # Mock forward to deterministically output an ascending sequence (1->2->3...)
        def mock_deterministic_forward(*args, **kwargs):
            tokens = kwargs.get("tokens", args[0] if args else kwargs.get("input_ids"))
            b, s = tokens.shape

            base_logits = torch.zeros(
                b, s, test_config.vocab_size, device=tokens.device, dtype=torch.bfloat16
            )
            next_toks = (tokens + 1).clamp(max=test_config.vocab_size - 1)
            base_logits.scatter_(2, next_toks.unsqueeze(-1), 100.0)

            # Cache hidden states for serial MTP computation
            env.engine.context.mtp_decoder_hidden_states = torch.zeros(
                s, 1, hidden_size, device=tokens.device, dtype=torch.bfloat16
            )
            if test_config.materialize_only_last_token_logits:
                base_logits = env.engine.context.last_token_logits(base_logits).unsqueeze(0)
            return base_logits

        def mock_compute_mtp_single_step(
            hidden_states, next_token_ids, position_ids, depth=None, eager=False, cache_key=None
        ):
            n = hidden_states.size(0)
            # Predict next_token_ids + 1 (continuing the ascending sequence)
            pred_toks = (next_token_ids + 1).clamp(max=test_config.vocab_size - 1)
            logits = torch.zeros(
                n, 1, test_config.vocab_size, device=hidden_states.device, dtype=torch.bfloat16
            )
            logits.scatter_(2, pred_toks.transpose(0, 1).unsqueeze(-1), 100.0)
            return hidden_states, logits

        unwrapped_model.forward = mock_deterministic_forward
        unwrapped_model.compute_mtp_single_step = mock_compute_mtp_single_step

        env.engine.add_request(
            request_id=0,
            prompt=torch.tensor([1, 2, 3, 4], device='cuda'),
            sampling_params=SamplingParams(
                num_tokens_to_generate=10, termination_id=99, detokenize_stop_sequence=True
            ),
        )

        # Stop word [6] will land in the middle of a speculative batch [5, 6, 7].
        # Token 7 should be truncated from the output.
        tracked_req = env.engine.get_request(0)
        tracked_req.stop_word_ids = [[6]]

        finished_requests = []
        while env.engine.has_unfinished_requests():
            res = env.engine.step_modern()
            finished_requests.extend(res["finished_requests"])

        finished_req = finished_requests[0]

        assert finished_req.status == Status.COMPLETED
        # The output should end exactly at the stop word, with no trailing tokens.
        assert finished_req.generated_tokens[-1] == 6, (
            f"Expected last token to be stop word 6, "
            f"got {finished_req.generated_tokens[-1]}. "
            f"Trailing tokens after stop word were not truncated. "
            f"Full output: {finished_req.generated_tokens}"
        )
        # Verify no tokens after the stop word exist
        assert 7 not in finished_req.generated_tokens, (
            f"Token 7 should have been truncated after stop word 6. "
            f"Full output: {finished_req.generated_tokens}"
        )

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize(
        "prompt_length,num_tokens_to_generate,num_speculative_tokens",
        [
            # Generates 5 tokens with spec=3 → step produces 4 tokens at a time.
            # After prefill, first decode step emits 4 tokens (seq 4→8), second step
            # would push to 12 but only 1 more is needed → must trim to exactly 5.
            (4, 5, 3),
            # Generates 2 tokens with spec=3 → step produces 4 tokens at a time.
            # After prefill, single decode step would emit 4 tokens but only 2 are
            # needed → must trim aggressively on the very first decode.
            (4, 2, 3),
            # Generates 1 token with spec=2 → step produces 3 tokens at a time.
            # Only 1 token is needed; the 2 speculative tokens must be discarded.
            (4, 1, 2),
            # Generates 7 tokens with spec=2 → step produces 3 tokens at a time.
            # 7 is not divisible by 3, so the final step must trim the excess token.
            (4, 7, 2),
        ],
        ids=[
            "overshoot_second_step",
            "overshoot_first_step",
            "single_token_generation",
            "non_divisible_boundary",
        ],
    )
    @pytest.mark.parametrize("sampling_backend", ["torch", "flashinfer"])
    @pytest.mark.parametrize("materialize_only_last_token_logits", [True, False])
    @torch.inference_mode()
    def test_speculative_tokens_exceed_max_sequence_length(
        self,
        prompt_length,
        num_tokens_to_generate,
        num_speculative_tokens,
        materialize_only_last_token_logits,
        sampling_backend,
    ):
        """Test that speculative decoding correctly trims output when speculative
        tokens would push the sequence beyond max_sequence_length.

        Exercises the real model forward pass (attention, KV cache, MTP layers)
        but substitutes deterministic logits after the forward to ensure all
        speculative tokens are accepted and the boundary trimming logic is
        actually exercised.
        """
        if sampling_backend == "flashinfer":
            pytest.importorskip("flashinfer")
        max_sequence_length = prompt_length + num_tokens_to_generate

        test_config = DynamicEngineTestConfig(
            num_requests=0,
            min_prompt_length=prompt_length,
            max_prompt_length=prompt_length,
            num_tokens_to_generate=num_tokens_to_generate,
            max_sequence_length=max_sequence_length,
            num_speculative_tokens=num_speculative_tokens,
            materialize_only_last_token_logits=materialize_only_last_token_logits,
            model_provider="gpt",
            position_embedding_type="rope",
            use_flashinfer_fused_rope=False,
            sampling_backend=sampling_backend,
        )
        env = self._build_test_env(test_config)

        unwrapped_model = env.engine.controller.inference_wrapped_model.model
        hidden_size = unwrapped_model.config.hidden_size

        # Wrap the real forward: run the actual model (attention, KV cache, etc.)
        # then replace the output logits with deterministic values so all
        # speculative tokens are accepted and sampling is predictable.
        real_forward = unwrapped_model.forward
        max_position_seen = -1

        def deterministic_forward(*args, **kwargs):
            nonlocal max_position_seen
            position_ids = kwargs.get("position_ids", args[1] if len(args) > 1 else None)
            assert position_ids is not None
            max_position_seen = max(max_position_seen, int(position_ids.max().item()))
            logits = real_forward(*args, **kwargs)
            # Overwrite with deterministic logits: always predict token 0.
            logits.zero_()
            logits[..., 0] = 100.0
            return logits

        # Wrap the real MTP step similarly.
        real_mtp = unwrapped_model.compute_mtp_single_step

        def deterministic_mtp(
            hidden_states, next_token_ids, position_ids, depth, eager=False, cache_key=None
        ):
            hidden_states, logits = real_mtp(
                hidden_states, next_token_ids, position_ids, depth, eager=eager, cache_key=cache_key
            )
            logits.zero_()
            logits[..., 0] = 100.0
            return hidden_states, logits

        unwrapped_model.forward = deterministic_forward
        unwrapped_model.compute_mtp_single_step = deterministic_mtp

        prompt = torch.zeros(prompt_length, dtype=torch.int64, device='cuda')
        env.engine.add_request(
            request_id=0,
            prompt=prompt,
            sampling_params=SamplingParams(
                num_tokens_to_generate=num_tokens_to_generate,
                termination_id=test_config.vocab_size - 1,  # Won't trigger naturally
            ),
        )

        finished_requests = []
        step_count = 0
        while env.engine.has_unfinished_requests():
            res = env.engine.step_modern()
            finished_requests.extend(res["finished_requests"])
            step_count += 1
            assert step_count < 100, "Engine did not converge"

        assert len(finished_requests) == 1
        finished_req = finished_requests[0]

        assert (
            finished_req.status == Status.COMPLETED
        ), f"Expected COMPLETED, got {finished_req.status}"
        assert len(finished_req.generated_tokens) == num_tokens_to_generate, (
            f"Expected exactly {num_tokens_to_generate} generated tokens, "
            f"got {len(finished_req.generated_tokens)}. "
            f"Speculative tokens were not correctly trimmed at the "
            f"max_sequence_length boundary. "
            f"Output: {finished_req.generated_tokens}"
        )

        # All tokens should be 0 (the deterministic prediction).
        assert all(
            t == 0 for t in finished_req.generated_tokens
        ), f"Expected all tokens to be 0, got {finished_req.generated_tokens}"

        # Verify engine state is clean after completion.
        assert max_position_seen < env.engine.context.max_sequence_length_for_model
        if num_tokens_to_generate == 2 and num_speculative_tokens == 3:
            assert max_position_seen >= max_sequence_length
        if num_tokens_to_generate == 5 and num_speculative_tokens == 3:
            assert max_position_seen == env.engine.context.max_sequence_length_for_model - 1
        assert env.engine.context.active_token_count == 0
        assert env.engine.context.total_request_count == 0

    @pytest.mark.parametrize("detokenize_stop_sequence", [True, False])
    def test_detokenize_stop_sequence_flag(self, detokenize_stop_sequence):
        """The earliest speculative stop wins and is either retained or stripped."""
        engine = types.SimpleNamespace(num_speculative_tokens=1)
        check = DynamicInferenceEngine._check_stop_words_for_request_post_append

        request = types.SimpleNamespace(
            generated_tokens=[1, 2, 3, 4, 5],
            generated_length=5,
            generated_log_probs=None,
            generated_top_n_logprobs=None,
            events=[],
            tpot=[],
            stop_word_ids=[[5], [4]],
            sampling_params=SamplingParams(detokenize_stop_sequence=detokenize_stop_sequence),
        )
        hit, trimmed, prompt_score_trim = check(engine, request)
        assert hit
        assert prompt_score_trim == 0
        if detokenize_stop_sequence:
            # Stop word kept
            assert request.generated_tokens == [1, 2, 3, 4]
            assert trimmed == 1
        else:
            # Stop word stripped
            assert request.generated_tokens == [1, 2, 3]
            assert trimmed == 2

    @pytest.mark.internal
    @pytest.mark.parametrize(
        "acceptance_mode", ["all_rejected", "all_accepted"], ids=["all_rejected", "all_accepted"]
    )
    @pytest.mark.parametrize("sampling_backend", ["torch", "flashinfer"])
    @pytest.mark.parametrize("materialize_only_last_token_logits", [True, False])
    @torch.inference_mode()
    def test_speculative_sequence_length_double_counting(
        self, acceptance_mode, materialize_only_last_token_logits, sampling_backend
    ):
        """Test to verify active_sequence_lengths is not double-counted.

        If active sequence length is double-counted during speculative decoding,
        the request will terminate prematurely before generating the requested tokens.

        The 'all_rejected' variant exercises the path where accepted_tokens=0
        (the + 1 term in the bookkeeping is correct by itself).
        The 'all_accepted' variant is the critical case: with accepted_tokens=2,
        a faulty formula that adds accepted_tokens on top of the KV length will
        over-count by 2 per step, finishing the request after only 4 of 6 tokens.
        """
        if sampling_backend == "flashinfer":
            pytest.importorskip("flashinfer")
        test_config = DynamicEngineTestConfig(
            num_requests=0,
            min_prompt_length=4,
            max_prompt_length=4,
            num_tokens_to_generate=6,
            max_sequence_length=10,  # Exactly prompt (4) + generate (6)
            context_max_requests=16,
            num_speculative_tokens=2,
            model_provider="gpt",
            materialize_only_last_token_logits=materialize_only_last_token_logits,
            use_fixed_output_lengths=False,
            context_max_tokens=512,
            position_embedding_type="none",
            sampling_backend=sampling_backend,
        )
        env = self._build_test_env(test_config)

        model = env.engine.controller.inference_wrapped_model.model
        hidden_size = model.config.hidden_size

        if acceptance_mode == "all_rejected":
            # Mock forward pass to return deterministic base logits.
            # Speculative tokens will be wrong (predicted by MTP as tokens + 5)
            # to guarantee rejection every time.
            def mock_mtp_forward(*args, **kwargs):
                tokens = kwargs.get("tokens", args[0] if args else kwargs.get("input_ids"))
                b, s = tokens.shape

                base_logits = torch.zeros(
                    b, s, test_config.vocab_size, device=tokens.device, dtype=torch.bfloat16
                )
                next_toks = (tokens + 1).clamp(max=test_config.vocab_size - 1)
                base_logits.scatter_(2, next_toks.unsqueeze(-1), 100.0)

                env.engine.context.mtp_decoder_hidden_states = torch.zeros(
                    s, 1, hidden_size, device=tokens.device, dtype=torch.bfloat16
                )
                if test_config.materialize_only_last_token_logits:
                    base_logits = env.engine.context.last_token_logits(base_logits).unsqueeze(0)
                return base_logits

            def mock_compute_mtp(*args_mtp, **kwargs_mtp):
                hidden_states = args_mtp[0] if args_mtp else kwargs_mtp["hidden_states"]
                next_token_ids = args_mtp[1] if len(args_mtp) > 1 else kwargs_mtp["next_token_ids"]
                n = hidden_states.size(0)
                wrong_toks = (next_token_ids + 5).clamp(max=test_config.vocab_size - 1)
                logits = torch.zeros(
                    n, 1, test_config.vocab_size, device=hidden_states.device, dtype=torch.bfloat16
                )
                logits.scatter_(2, wrong_toks.transpose(0, 1).unsqueeze(-1), 100.0)
                return hidden_states, logits

            model.forward = mock_mtp_forward
            model.compute_mtp_single_step = mock_compute_mtp
        else:
            # Wrap real forward and MTP: run the actual model, then overwrite
            # logits so both base and MTP predict token 0 → all accepted.
            real_forward = model.forward

            def deterministic_forward(*args, **kwargs):
                logits = real_forward(*args, **kwargs)
                logits.zero_()
                logits[..., 0] = 100.0
                return logits

            real_mtp = model.compute_mtp_single_step

            def deterministic_mtp(
                hidden_states, next_token_ids, position_ids, depth, eager=False, cache_key=None
            ):
                hidden_states, logits = real_mtp(
                    hidden_states,
                    next_token_ids,
                    position_ids,
                    depth,
                    eager=eager,
                    cache_key=cache_key,
                )
                logits.zero_()
                logits[..., 0] = 100.0
                return hidden_states, logits

            model.forward = deterministic_forward
            model.compute_mtp_single_step = deterministic_mtp

        env.engine.add_request(
            request_id=0,
            prompt=torch.tensor([1, 2, 3, 4], device='cuda'),
            sampling_params=SamplingParams(num_tokens_to_generate=6, termination_id=99),
        )

        finished_requests = []
        while env.engine.has_unfinished_requests():
            res = env.engine.step_modern()
            finished_requests.extend(res["finished_requests"])

        finished_req = finished_requests[0]

        # If there is double counting, the tracked active length will outpace the actual
        # generated tokens, causing premature termination when it thinks it hit max_sequence_length.
        assert finished_req.status == Status.COMPLETED
        assert (
            len(finished_req.generated_tokens) == 6
        ), f"Expected 6 tokens, got {len(finished_req.generated_tokens)}. Double counting occurred."

    @pytest.mark.internal
    @torch.inference_mode()
    def test_speculative_commit_pass_follows_async_compaction(self):
        """Each draft-KV commit row comes from its own request after async compaction.

        Three requests decode with two speculative tokens, every draft accepted, under async
        scheduling with the MTP draft KV cache. The first finishes after one decode step, so
        overlap resolution moves the third into its row while the next forward is in flight.
        That forward's hidden states and input tokens keep the old row order. Every row of the
        following commit pass must still pair a request's own hidden state at the position it
        writes with that request's next token.
        """
        vocab = DynamicEngineTestConfig.vocab_size
        test_config = DynamicEngineTestConfig(
            num_requests=0,
            max_prompt_length=26,
            num_tokens_to_generate=16,
            context_max_requests=4,
            num_speculative_tokens=2,
            mtp_use_repeated_layer=True,
            async_sched_mode=AsyncScheduleMode.ASYNC,
        )
        env = self._build_test_env(test_config)
        engine, context = env.engine, env.engine.context
        assert context.enable_mtp_kv_cache
        model = engine.controller.inference_wrapped_model.model
        hidden_size = model.config.hidden_size

        def successor(tokens, positions):
            # Never the termination ID (vocab - 1).
            return 1 + (tokens * 7 + positions * 13 + 5) % (vocab - 3)

        def forward(input_ids, position_ids, *args, **kwargs):
            # Greedy successor of each (token, position); each hidden row records both.
            tokens, positions = input_ids[0].long(), position_ids[0].long()
            logits = torch.zeros(
                1, tokens.numel(), vocab, device=tokens.device, dtype=torch.bfloat16
            )
            logits[0].scatter_(1, successor(tokens, positions)[:, None], 100.0)
            hidden = torch.zeros(
                tokens.numel(), 1, hidden_size, device=tokens.device, dtype=torch.bfloat16
            )
            hidden[:, 0, 0] = tokens
            hidden[:, 0, 1] = positions % 256
            hidden[:, 0, 2] = positions // 256
            context.mtp_decoder_hidden_states = hidden
            if test_config.materialize_only_last_token_logits:
                logits = context.last_token_logits(logits).unsqueeze(0)
            return logits

        def draft(hidden_states, next_token_ids, position_ids, *args, **kwargs):
            # The head drafts the main model's successor, so every draft is accepted.
            drafts = successor(next_token_ids[0].long(), position_ids[0].long())
            logits = torch.zeros(drafts.numel(), 1, vocab, device=drafts.device)
            logits[:, 0].scatter_(1, drafts[:, None], 100.0)
            return hidden_states, logits

        commit_rows = []

        def commit_forward(hidden_states, next_token_ids, *args, inference_context, **kwargs):
            if inference_context.mtp_metadata.forward_mode is MTPForwardMode.COMMIT:
                total = inference_context.active_token_count
                encoded = hidden_states[:total, 0, :3].float().round().long()
                commit_rows.append(
                    (
                        inference_context.gpu_view.token_to_pos_ids[:total].long().cpu(),
                        encoded[:, 1].cpu() + 256 * encoded[:, 2].cpu(),
                        encoded[:, 0].cpu(),
                        next_token_ids[0, :total].long().cpu(),
                    )
                )
            return hidden_states

        compactions = []
        compact = engine.controller._compact_async_sched_forward

        def record_compaction(survivor_idxs):
            compactions.append(survivor_idxs.cpu().tolist())
            return compact(survivor_idxs)

        model.forward = forward
        model.compute_mtp_single_step = draft
        model.mtp.layers[0].forward_single_position = commit_forward
        engine.controller._compact_async_sched_forward = record_compaction

        # Each prompt continues the successor chain, so a request's whole sequence is known.
        streams = {}
        for request_id, (seed, prompt_length, limit) in enumerate(
            [(11, 10, 4), (23, 18, 16), (37, 26, 16)]
        ):
            sequence = [seed]
            while len(sequence) < prompt_length + limit:
                sequence.append(int(successor(sequence[-1], len(sequence) - 1)))
            streams[request_id] = sequence[prompt_length:]
            engine.add_request(
                request_id,
                sequence[:prompt_length],
                SamplingParams(num_tokens_to_generate=limit, termination_id=vocab - 1, top_k=1),
            )

        finished = {}
        while engine.has_unfinished_requests():
            for request in engine.step_modern()["finished_requests"]:
                finished[request.request_id] = list(request.generated_tokens)

        assert finished == streams
        # Request 0 finished first and request 2 moved into its row.
        assert [2, 1] in compactions, compactions
        assert commit_rows, "the commit pass never ran"
        for written, read, token, next_token in commit_rows:
            assert torch.equal(read, written), (read.tolist(), written.tolist())
            assert torch.equal(next_token, successor(token, read)), (
                token.tolist(),
                next_token.tolist(),
            )

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    @pytest.mark.parametrize("sampling_backend", ["torch", "flashinfer"])
    @pytest.mark.parametrize("materialize_only_last_token_logits", [True, False])
    def test_speculative_decoding_with_eviction_and_swapping(
        self, materialize_only_last_token_logits, sampling_backend
    ):
        """Test that speculative decoding works correctly when requests are paused and evicted.

        This exercises the `_swap_book_keeping_tensors` logic with the 2D `new_speculative_tokens`
        tensor, ensuring no dimensional mismatch or index errors occur during tensor swapping.
        """
        if sampling_backend == "flashinfer":
            pytest.importorskip("flashinfer")
        # Very constrained memory environment to force pausing and eviction
        test_config = DynamicEngineTestConfig(
            num_requests=3,
            min_prompt_length=256,
            max_prompt_length=256,
            num_tokens_to_generate=512,
            context_block_size_tokens=256,
            num_speculative_tokens=2,
            context_buffer_size_gb=0.00064,  # 640 KB
            context_paused_buffer_size_gb=0.0,  # 0 paused buffer forces immediate eviction
            model_provider="gpt",
            materialize_only_last_token_logits=materialize_only_last_token_logits,
            use_fixed_output_lengths=True,
            sampling_backend=sampling_backend,
        )

        env = self._build_test_env(test_config)

        unwrapped_model = env.engine.controller.inference_wrapped_model.model
        hidden_size = unwrapped_model.config.hidden_size

        # Mock forward pass to return safe, deterministic logits to avoid NaN/Inf crashes
        # in torch.multinomial caused by randomly initialized weights.
        def mock_safe_forward(*args, **kwargs):
            tokens = kwargs.get("tokens", args[0] if args else kwargs.get("input_ids"))
            b, s = tokens.shape

            base_logits = torch.zeros(
                b, s, test_config.vocab_size, device=tokens.device, dtype=torch.bfloat16
            )
            base_logits[:, :, 0] = 100.0  # Force model to deterministically pick token 0

            # Cache hidden states for serial MTP computation
            env.engine.context.mtp_decoder_hidden_states = torch.zeros(
                s, 1, hidden_size, device=tokens.device, dtype=torch.bfloat16
            )
            if test_config.materialize_only_last_token_logits:
                base_logits = env.engine.context.last_token_logits(base_logits).unsqueeze(0)
            return base_logits

        def mock_compute_mtp_single_step(
            hidden_states, next_token_ids, position_ids, depth=None, eager=False, cache_key=None
        ):
            n = hidden_states.size(0)
            logits = torch.zeros(
                n, 1, test_config.vocab_size, device=hidden_states.device, dtype=torch.bfloat16
            )
            logits[:, :, 0] = 100.0  # Force speculative heads to also pick token 0
            return hidden_states, logits

        unwrapped_model.forward = mock_safe_forward
        unwrapped_model.compute_mtp_single_step = mock_compute_mtp_single_step

        # Add all requests at once. They will all start prefill, but as they generate
        # and request more blocks, the engine will run out of active blocks.
        # Since paused_buffer_size is 0, any request that pauses will immediately
        # overflow the paused buffer and trigger an eviction.
        for request in env.requests:
            request.sampling_params.num_tokens_to_generate = 512
            env.engine._add_request(request)

        eviction_occurred = False
        finished_requests = []

        while env.engine.has_unfinished_requests():
            evicted_before = env.engine.evicted_request_count
            result = env.engine.step_modern()
            finished_requests.extend(result["finished_requests"])
            if env.engine.evicted_request_count > evicted_before:
                eviction_occurred = True

        assert (
            eviction_occurred
        ), "Test failed to trigger an eviction. The test environment memory wasn't tight enough."

        for request in finished_requests:
            assert request.status == Status.COMPLETED, f"Request {request.request_id} failed."
            assert (
                len(request.generated_tokens) == request.sampling_params.num_tokens_to_generate
            ), f"Request {request.request_id} didn't generate expected tokens."

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    def test_speculative_decoding_with_prefix_caching(self):
        """Test that speculative decoding works correctly when prefix caching is enabled.

        Two requests share the same prompt prefix. The second request should reuse
        cached KV blocks from the first and still generate correctly with spec decoding.
        """
        test_config = DynamicEngineTestConfig(
            num_requests=0,  # Added manually below
            min_prompt_length=256,
            max_prompt_length=256,
            num_tokens_to_generate=4,
            num_speculative_tokens=2,
            enable_prefix_caching=True,  # Set at config level
            context_block_size_tokens=256,  # Ensure exact 1 block per prompt
            materialize_only_last_token_logits=False,
            model_provider="gpt",
            context_max_tokens=4096,
            context_max_requests=512,
            max_sequence_length=1024,
        )
        env = self._build_test_env(test_config)

        # Create two pairs of requests with identical shared prefixes.
        shared_prompt_a = torch.randint(
            0, test_config.vocab_size - 1, (256,), dtype=torch.int64, device='cuda'
        )
        shared_prompt_b = torch.randint(
            0, test_config.vocab_size - 1, (256,), dtype=torch.int64, device='cuda'
        )

        prompts = [shared_prompt_a, shared_prompt_a, shared_prompt_b, shared_prompt_b]

        for i, prompt in enumerate(prompts):
            # Using the clean public API guarantees correct hashing and dataclass creation
            env.engine.add_request(
                request_id=i,
                prompt=prompt.clone(),
                sampling_params=SamplingParams(num_tokens_to_generate=128, termination_id=99),
            )

        # The first async call admits Req 0 and 2 and primes their prefill forward.
        # Req 1 and 3 remain queued while the matching prefix blocks are pending.
        env.engine.step_modern()

        # The second call consumes those prefills, admits the deferred requests using
        # the now-populated prefix blocks, and launches the resulting mixed batch.
        env.engine.step_modern()

        # 4 requests. 2 unique prefixes (1 block each).
        # Without sharing, we'd need 8 blocks + 1 dummy = 9 active_used.
        # With sharing, we need 2 shared blocks + 4 generation blocks + 1 dummy = 7 active_used.
        active_used = env.engine.context.kv_block_allocator.get_active_used()
        assert (
            active_used <= 7
        ), f"Prefix caching failed, expected <= 7 active blocks but got {active_used}"

        while env.engine.has_unfinished_requests():
            env.engine.step_modern()

        # Context should be clean after all requests finish.
        assert env.engine.context.active_token_count == 0
        assert env.engine.context.total_request_count == 0

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    def test_speculative_decoding_chunked_prefill_and_prefix_caching(self):
        """End-to-end test combining speculative decoding, chunked prefill, and prefix caching.

        Verifies that all three features interact correctly:
        - Prefix caching shares KV blocks between requests with common prompts
        - Chunked prefill processes long prompts in chunks
        - Speculative decoding generates multiple tokens per step
        """
        test_config = DynamicEngineTestConfig(
            num_requests=0,
            min_prompt_length=512,
            max_prompt_length=512,
            num_tokens_to_generate=128,
            num_speculative_tokens=2,
            materialize_only_last_token_logits=False,
            enable_chunked_prefill=True,
            enable_prefix_caching=True,  # Set at config level
            context_block_size_tokens=256,
            model_provider="gpt",
            context_max_tokens=1536,  # Force chunking
            context_max_requests=48,
        )
        env = self._build_test_env(test_config)

        # Create identical prompts for all 4 requests
        shared_prompt = torch.randint(
            0, test_config.vocab_size - 1, (512,), dtype=torch.int64, device='cuda'
        )

        for i in range(4):
            env.engine.add_request(
                request_id=i,
                prompt=shared_prompt.clone(),
                sampling_params=SamplingParams(num_tokens_to_generate=128, termination_id=99),
            )

        while env.engine.has_unfinished_requests():
            env.engine.step_modern()

        assert env.engine.context.active_token_count == 0
        assert env.engine.context.total_request_count == 0

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    def test_speculative_decoding_stats_exclude_prefill(self):
        """Test that MTP acceptance stats are cumulative and exclude prefill requests.

        Prefill requests don't get MTP speculative proposals (MTP heads only run for
        decode requests). Verify that:
        1. Stats accumulate across the engine lifetime (no reset between logging).
        2. Prefill steps don't inflate _spec_tokens_proposed.
        3. The acceptance rate reflects only decode steps.
        """
        test_config = DynamicEngineTestConfig(
            num_requests=0,  # Added manually below to stagger prefill vs decode
            min_prompt_length=4,
            max_prompt_length=4,
            num_tokens_to_generate=10,
            num_speculative_tokens=2,
            materialize_only_last_token_logits=False,
            model_provider="gpt",
        )
        env = self._build_test_env(test_config)
        unwrapped_model = env.engine.controller.inference_wrapped_model.model
        hidden_size = unwrapped_model.config.hidden_size

        # Mock forward: all tokens get the same high-probability logit so every
        # speculative token is accepted (acceptance rate should be 100%).
        def mock_mtp_forward(*args, **kwargs):
            tokens = kwargs.get("tokens", args[0] if args else kwargs.get("input_ids"))
            base_logits = torch.zeros(
                tokens.size(0),
                tokens.size(1),
                test_config.vocab_size,
                device=tokens.device,
                dtype=torch.bfloat16,
            )
            base_logits[:, :, 0] = 100.0
            env.engine.context.mtp_decoder_hidden_states = torch.zeros(
                tokens.size(1), 1, hidden_size, device=tokens.device, dtype=torch.bfloat16
            )
            return base_logits

        def mock_compute_mtp_single_step(
            hidden_states, next_token_ids, position_ids, depth, eager=False, cache_key=None
        ):
            n = hidden_states.size(0)
            logits = torch.zeros(
                n, 1, test_config.vocab_size, device=hidden_states.device, dtype=torch.bfloat16
            )
            logits[:, :, 0] = 100.0
            return hidden_states, logits

        unwrapped_model.forward = mock_mtp_forward
        unwrapped_model.compute_mtp_single_step = mock_compute_mtp_single_step

        # Verify counters start at zero.
        assert sum(env.engine._spec_tokens_proposed_per_pos) == 0
        assert sum(env.engine._spec_tokens_accepted_per_pos) == 0
        assert env.engine._spec_steps == 0

        # Add first request and run through prefill + some decode steps.
        env.engine.add_request(
            request_id=0,
            prompt=torch.randint(
                0, test_config.vocab_size - 1, (4,), dtype=torch.int64, device='cuda'
            ),
            sampling_params=SamplingParams(num_tokens_to_generate=10, termination_id=-1),
        )

        # The first async call only primes request 0's prefill forward.
        env.engine.step_modern()
        assert sum(env.engine._spec_tokens_proposed_per_pos) == 0
        assert sum(env.engine._spec_tokens_accepted_per_pos) == 0
        assert env.engine._spec_steps == 0

        # The second call consumes the prefill and launches the first decode.
        # The prefill result has accepted_tokens=None, so it must not increment stats.
        env.engine.step_modern()
        proposed_after_prefill = sum(env.engine._spec_tokens_proposed_per_pos)
        accepted_after_prefill = sum(env.engine._spec_tokens_accepted_per_pos)
        assert proposed_after_prefill == 0, "Prefill step should not propose any spec tokens"
        assert accepted_after_prefill == 0, "Prefill step should not accept any spec tokens"
        assert env.engine._spec_steps == 0, "Prefill step should not count as a spec step"

        # Consume the first decode for request 0; it should count spec tokens.
        env.engine.step_modern()
        assert (
            sum(env.engine._spec_tokens_proposed_per_pos) > proposed_after_prefill
        ), "Decode step should have incremented _spec_tokens_proposed_per_pos"
        assert (
            sum(env.engine._spec_tokens_accepted_per_pos) > accepted_after_prefill
        ), "With deterministic mock, decode step should have accepted spec tokens"

        # Now add a second request while request 0 is decoding. This makes the
        # next call launch a mixed prefill (req 1) + decode (req 0) batch.
        env.engine.add_request(
            request_id=1,
            prompt=torch.randint(
                0, test_config.vocab_size - 1, (4,), dtype=torch.int64, device='cuda'
            ),
            sampling_params=SamplingParams(num_tokens_to_generate=10, termination_id=-1),
        )

        # This call consumes the already-pending decode-only batch, then admits
        # request 1 and launches a mixed prefill/decode batch.
        env.engine.step_modern()

        proposed_before_mixed = sum(env.engine._spec_tokens_proposed_per_pos)
        # Consume the mixed batch. Only request 0 was decoding in that batch.
        env.engine.step_modern()
        proposed_after_mixed = sum(env.engine._spec_tokens_proposed_per_pos)

        # In the mixed step, only the decode request (req 0) should contribute to
        # proposed count, NOT the prefilling request (req 1). With 2 spec tokens and
        # 1 decode request, proposed should increase by exactly 2.
        proposed_delta = proposed_after_mixed - proposed_before_mixed
        assert proposed_delta == test_config.num_speculative_tokens, (
            f"Mixed prefill+decode step: expected proposed delta of "
            f"{test_config.num_speculative_tokens} (1 decode request), got {proposed_delta}"
        )

        # Run to completion.
        while env.engine.has_unfinished_requests():
            env.engine.step_modern()

        # Stats should be cumulative (non-zero after all requests finish).
        total_proposed = sum(env.engine._spec_tokens_proposed_per_pos)
        total_accepted = sum(env.engine._spec_tokens_accepted_per_pos)
        assert total_proposed > 0
        assert total_accepted > 0
        assert env.engine._spec_steps > 0

        # With deterministic mock (all tokens accepted), acceptance rate should be 100%.
        acceptance_rate = total_accepted / total_proposed
        assert (
            acceptance_rate == 1.0
        ), f"Expected 100% acceptance with deterministic mock, got {acceptance_rate * 100:.1f}%"

        # With deterministic mock, every position should have 100% acceptance.
        for pos in range(test_config.num_speculative_tokens):
            assert (
                env.engine._spec_tokens_proposed_per_pos[pos] > 0
            ), f"Position {pos} should have proposals"
            pos_rate = (
                env.engine._spec_tokens_accepted_per_pos[pos]
                / env.engine._spec_tokens_proposed_per_pos[pos]
            )
            assert pos_rate == 1.0, (
                f"Expected 100% acceptance at position {pos} with deterministic mock, "
                f"got {pos_rate * 100:.1f}%"
            )

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize("skip_prompt_log_probs", [True, False])
    @torch.inference_mode()
    def test_speculative_decoding_logprobs(self, skip_prompt_log_probs: bool):
        """Test that log probabilities are correctly computed with speculative decoding.

        Verifies:
        1. generated_log_probs are returned for all generated tokens (including accepted
           speculative tokens and newly sampled tokens).
        2. prompt_log_probs respect the skip_prompt_log_probs flag.
        3. The number of log probs matches the number of generated tokens.
        """
        test_config = DynamicEngineTestConfig(
            num_requests=0,
            min_prompt_length=4,
            max_prompt_length=8,
            num_tokens_to_generate=8,
            num_speculative_tokens=2,
            materialize_only_last_token_logits=False,
            model_provider="gpt",
        )
        env = self._build_test_env(test_config)

        unwrapped_model = env.engine.controller.inference_wrapped_model.model
        hidden_size = unwrapped_model.config.hidden_size

        # Mock forward to return deterministic logits so speculative tokens are accepted.
        def mock_deterministic_forward(*args, **kwargs):
            tokens = kwargs.get("tokens", args[0] if args else kwargs.get("input_ids"))
            b, s = tokens.shape
            base_logits = torch.randn(
                b, s, test_config.vocab_size, device=tokens.device, dtype=torch.bfloat16
            )
            # Make token 0 very likely so speculative tokens get accepted.
            base_logits[:, :, 0] = 100.0
            env.engine.context.mtp_decoder_hidden_states = torch.zeros(
                s, 1, hidden_size, device=tokens.device, dtype=torch.bfloat16
            )
            return base_logits

        def mock_compute_mtp_single_step(
            hidden_states, next_token_ids, position_ids, depth=None, eager=False, cache_key=None
        ):
            n = hidden_states.size(0)
            logits = torch.randn(
                n, 1, test_config.vocab_size, device=hidden_states.device, dtype=torch.bfloat16
            )
            logits[:, :, 0] = 100.0
            return hidden_states, logits

        unwrapped_model.forward = mock_deterministic_forward
        unwrapped_model.compute_mtp_single_step = mock_compute_mtp_single_step

        # Add requests with log probs enabled and varying prompt lengths.
        num_requests = 3
        prompt_lengths = [4, 6, 8]
        for i in range(num_requests):
            prompt = torch.randint(
                0, test_config.vocab_size - 1, (prompt_lengths[i],), device='cuda'
            )
            env.engine.add_request(
                request_id=i,
                prompt=prompt,
                sampling_params=SamplingParams(
                    num_tokens_to_generate=8,
                    termination_id=test_config.vocab_size - 1,
                    return_log_probs=True,
                    skip_prompt_log_probs=skip_prompt_log_probs,
                    top_k=1,
                ),
            )

        # Run to completion.
        finished_requests = []
        while env.engine.has_unfinished_requests():
            res = env.engine.step_modern()
            finished_requests.extend(res["finished_requests"])

        assert len(finished_requests) == num_requests

        for req in finished_requests:
            assert (
                req.status == Status.COMPLETED
            ), f"Request {req.request_id} not completed: {req.status}"

            # Generated log probs should match generated token count.
            assert (
                req.generated_log_probs is not None
            ), f"Request {req.request_id}: generated_log_probs is None"
            assert len(req.generated_log_probs) == len(req.generated_tokens), (
                f"Request {req.request_id}: log probs count {len(req.generated_log_probs)} "
                f"!= token count {len(req.generated_tokens)}"
            )

            # All log probs should be valid floats (negative, since they're log probabilities).
            # With logit=100 for the chosen token, log_softmax is very close to 0.
            for j, lp in enumerate(req.generated_log_probs):
                assert isinstance(
                    lp, float
                ), f"Request {req.request_id}, token {j}: log prob is not float"
                assert -0.1 < lp <= 0.0, (
                    f"Request {req.request_id}, token {j}: "
                    f"expected log prob near 0.0 (high confidence), got {lp}"
                )

            # Prompt log probs check.
            prompt_length = prompt_lengths[req.request_id]
            if skip_prompt_log_probs:
                assert req.prompt_log_probs is None or len(req.prompt_log_probs) == 0
            else:
                assert req.prompt_log_probs is not None
                assert len(req.prompt_log_probs) == prompt_length - 1, (
                    f"Request {req.request_id}: expected {prompt_length - 1} "
                    f"prompt log probs, got {len(req.prompt_log_probs)}"
                )

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize("skip_prompt_log_probs", [True, False])
    @torch.inference_mode()
    def test_speculative_decoding_top_n_logprobs(self, skip_prompt_log_probs: bool):
        """Test that top-N log probabilities are correctly computed with speculative decoding.

        Verifies:
        1. generated_top_n_logprobs are returned for all generated tokens.
        2. Each top-n dict has the expected number of entries (<= top_n).
        3. The selected token appears in the top-n with a matching log prob value.
        4. prompt_top_n_logprobs respect the skip_prompt_log_probs flag.
        """
        test_config = DynamicEngineTestConfig(
            num_requests=0,
            min_prompt_length=4,
            max_prompt_length=8,
            num_tokens_to_generate=6,
            num_speculative_tokens=2,
            materialize_only_last_token_logits=False,
            model_provider="gpt",
        )
        env = self._build_test_env(test_config)

        # Override detokenize to produce unique strings per token ID so the
        # top-n dict doesn't collapse all entries to a single key.
        env.engine.controller.tokenizer.detokenize = lambda tokens, **kw: f"tok_{tokens[0]}"

        unwrapped_model = env.engine.controller.inference_wrapped_model.model
        hidden_size = unwrapped_model.config.hidden_size

        def mock_deterministic_forward(*args, **kwargs):
            tokens = kwargs.get("tokens", args[0] if args else kwargs.get("input_ids"))
            b, s = tokens.shape
            base_logits = torch.randn(
                b, s, test_config.vocab_size, device=tokens.device, dtype=torch.bfloat16
            )
            base_logits[:, :, 0] = 100.0
            env.engine.context.mtp_decoder_hidden_states = torch.zeros(
                s, 1, hidden_size, device=tokens.device, dtype=torch.bfloat16
            )
            return base_logits

        def mock_compute_mtp_single_step(
            hidden_states, next_token_ids, position_ids, depth=None, eager=False, cache_key=None
        ):
            n = hidden_states.size(0)
            logits = torch.randn(
                n, 1, test_config.vocab_size, device=hidden_states.device, dtype=torch.bfloat16
            )
            logits[:, :, 0] = 100.0
            return hidden_states, logits

        unwrapped_model.forward = mock_deterministic_forward
        unwrapped_model.compute_mtp_single_step = mock_compute_mtp_single_step

        # top_n must be >= top_k so the sampled token is guaranteed to appear
        # in the top-n dict for the consistency check below.
        top_n = 10
        num_requests = 3
        prompt_lengths = [4, 6, 8]
        for i in range(num_requests):
            prompt = torch.randint(
                0, test_config.vocab_size - 1, (prompt_lengths[i],), device='cuda'
            )
            env.engine.add_request(
                request_id=i,
                prompt=prompt,
                sampling_params=SamplingParams(
                    num_tokens_to_generate=6,
                    termination_id=test_config.vocab_size - 1,
                    return_log_probs=True,
                    top_n_logprobs=top_n,
                    skip_prompt_log_probs=skip_prompt_log_probs,
                    top_k=1,
                ),
            )

        finished_requests = []
        while env.engine.has_unfinished_requests():
            res = env.engine.step_modern()
            finished_requests.extend(res["finished_requests"])

        assert len(finished_requests) == num_requests

        for req in finished_requests:
            assert req.status == Status.COMPLETED

            # Validate generated top-n logprobs.
            assert (
                req.generated_top_n_logprobs is not None
            ), f"Request {req.request_id}: generated_top_n_logprobs is None"
            assert len(req.generated_top_n_logprobs) == len(req.generated_tokens), (
                f"Request {req.request_id}: top-n count {len(req.generated_top_n_logprobs)} "
                f"!= token count {len(req.generated_tokens)}"
            )

            for j, top_n_dict in enumerate(req.generated_top_n_logprobs):
                assert isinstance(
                    top_n_dict, dict
                ), f"Request {req.request_id}, token {j}: top_n_dict is not a dict"
                assert 0 < len(top_n_dict) <= top_n, (
                    f"Request {req.request_id}, token {j}: "
                    f"top-n has {len(top_n_dict)} entries, expected 1..{top_n}"
                )

            # Validate consistency: selected token's log prob should appear in top-n.
            if req.generated_log_probs is not None:
                for j, (lp, top_n_dict, token_id) in enumerate(
                    zip(req.generated_log_probs, req.generated_top_n_logprobs, req.generated_tokens)
                ):
                    token_str = env.engine.controller.tokenizer.detokenize([token_id])
                    assert token_str in top_n_dict, (
                        f"Request {req.request_id}, token {j}: "
                        f"selected token '{token_str}' not in top-n keys {list(top_n_dict.keys())}"
                    )
                    assert abs(lp - top_n_dict[token_str]) < 0.01, (
                        f"Request {req.request_id}, token {j}: "
                        f"log_prob {lp} vs top-n {top_n_dict[token_str]}"
                    )

            # Validate prompt top-n logprobs.
            if not skip_prompt_log_probs:
                assert (
                    req.prompt_top_n_logprobs is not None
                ), f"Request {req.request_id}: prompt_top_n_logprobs is None"
                assert len(req.prompt_top_n_logprobs) > 0
                for j, top_n_dict in enumerate(req.prompt_top_n_logprobs):
                    assert isinstance(top_n_dict, dict)
                    assert 0 < len(top_n_dict) <= top_n
            else:
                assert req.prompt_top_n_logprobs is None or len(req.prompt_top_n_logprobs) == 0

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    def test_speculative_decoding_top_n_logprobs_mixed_top_n(self):
        """Test speculative decoding with different top_n_logprobs values per request.

        Verifies:
        1. Requests with top_n=0 do not receive top-n logprobs.
        2. Requests with different top_n values get the correct number of entries.
        3. Mixed top_n values in the same batch work correctly.
        """
        test_config = DynamicEngineTestConfig(
            num_requests=0,
            min_prompt_length=4,
            max_prompt_length=4,
            num_tokens_to_generate=4,
            num_speculative_tokens=2,
            materialize_only_last_token_logits=False,
            model_provider="gpt",
        )
        env = self._build_test_env(test_config)

        env.engine.controller.tokenizer.detokenize = lambda tokens, **kw: f"tok_{tokens[0]}"

        unwrapped_model = env.engine.controller.inference_wrapped_model.model
        hidden_size = unwrapped_model.config.hidden_size

        def mock_deterministic_forward(*args, **kwargs):
            tokens = kwargs.get("tokens", args[0] if args else kwargs.get("input_ids"))
            b, s = tokens.shape
            base_logits = torch.randn(
                b, s, test_config.vocab_size, device=tokens.device, dtype=torch.bfloat16
            )
            base_logits[:, :, 0] = 100.0
            env.engine.context.mtp_decoder_hidden_states = torch.zeros(
                s, 1, hidden_size, device=tokens.device, dtype=torch.bfloat16
            )
            return base_logits

        def mock_compute_mtp_single_step(
            hidden_states, next_token_ids, position_ids, depth=None, eager=False, cache_key=None
        ):
            n = hidden_states.size(0)
            logits = torch.randn(
                n, 1, test_config.vocab_size, device=hidden_states.device, dtype=torch.bfloat16
            )
            logits[:, :, 0] = 100.0
            return hidden_states, logits

        unwrapped_model.forward = mock_deterministic_forward
        unwrapped_model.compute_mtp_single_step = mock_compute_mtp_single_step

        # Request 0: top_n=3, Request 1: top_n=0 (no top-n), Request 2: top_n=10.
        top_n_values = [3, 0, 10]
        for i in range(3):
            prompt = torch.randint(0, test_config.vocab_size - 1, (4,), device='cuda')
            env.engine.add_request(
                request_id=i,
                prompt=prompt,
                sampling_params=SamplingParams(
                    num_tokens_to_generate=4,
                    termination_id=test_config.vocab_size - 1,
                    return_log_probs=True,
                    top_n_logprobs=top_n_values[i],
                    top_k=1,
                ),
            )

        finished_requests = []
        while env.engine.has_unfinished_requests():
            res = env.engine.step_modern()
            finished_requests.extend(res["finished_requests"])

        assert len(finished_requests) == 3

        for req in finished_requests:
            assert req.status == Status.COMPLETED
            req_top_n = top_n_values[req.request_id]

            if req_top_n == 0:
                assert req.generated_top_n_logprobs is None or all(
                    d is None or len(d) == 0 for d in (req.generated_top_n_logprobs or [])
                ), f"Request {req.request_id}: should have no top-n logprobs"
            else:
                assert req.generated_top_n_logprobs is not None
                assert len(req.generated_top_n_logprobs) == len(req.generated_tokens)
                for j, top_n_dict in enumerate(req.generated_top_n_logprobs):
                    assert isinstance(top_n_dict, dict)
                    assert 0 < len(top_n_dict) <= req_top_n, (
                        f"Request {req.request_id}, token {j}: "
                        f"expected <= {req_top_n} entries, got {len(top_n_dict)}"
                    )

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize(
        "sampling_params_kwargs",
        [
            pytest.param({"top_k": 10}, id="top_k_10"),
            pytest.param({"top_p": 0.9, "top_k": 0}, id="top_p_0.9"),
            pytest.param({"temperature": 0.8, "top_k": 10}, id="temp_0.8_top_k_10"),
        ],
    )
    @torch.inference_mode()
    def test_speculative_decoding_non_greedy_sampling(self, sampling_params_kwargs: dict):
        """Test that speculative decoding works correctly with non-greedy sampling.

        Exercises top-k, top-p, and temperature sampling through the full engine
        pipeline with speculative tokens. Verifies:
        1. All requests complete without errors.
        2. Generated tokens are within the valid vocab range.
        3. The generated token count is correct.
        4. Log probs are consistent with the generated tokens.
        """
        test_config = DynamicEngineTestConfig(
            num_requests=0,
            min_prompt_length=4,
            max_prompt_length=8,
            num_tokens_to_generate=10,
            num_speculative_tokens=2,
            materialize_only_last_token_logits=False,
            model_provider="gpt",
        )
        env = self._build_test_env(test_config)

        num_requests = 4
        prompt_lengths = [4, 5, 6, 8]
        for i in range(num_requests):
            prompt = torch.randint(
                0, test_config.vocab_size - 1, (prompt_lengths[i],), device='cuda'
            )
            params = SamplingParams(
                num_tokens_to_generate=10,
                termination_id=test_config.vocab_size - 1,
                return_log_probs=True,
                **sampling_params_kwargs,
            )
            env.engine.add_request(request_id=i, prompt=prompt, sampling_params=params)

        finished_requests = []
        while env.engine.has_unfinished_requests():
            res = env.engine.step_modern()
            finished_requests.extend(res["finished_requests"])

        assert len(finished_requests) == num_requests

        for req in finished_requests:
            assert (
                req.status == Status.COMPLETED
            ), f"Request {req.request_id} not completed: {req.status}"

            # Generated tokens should be within valid vocab range.
            for j, tok in enumerate(req.generated_tokens):
                assert 0 <= tok < test_config.vocab_size, (
                    f"Request {req.request_id}, token {j}: "
                    f"token {tok} out of vocab range [0, {test_config.vocab_size})"
                )

            # Log probs count must match token count.
            assert req.generated_log_probs is not None
            assert len(req.generated_log_probs) == len(req.generated_tokens), (
                f"Request {req.request_id}: log probs count {len(req.generated_log_probs)} "
                f"!= token count {len(req.generated_tokens)}"
            )

            # All log probs should be valid (non-positive).
            for j, lp in enumerate(req.generated_log_probs):
                assert lp <= 0.0, f"Request {req.request_id}, token {j}: log prob {lp} > 0"

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    def test_speculative_decoding_non_greedy_with_top_n_logprobs(self):
        """Test speculative decoding with non-greedy sampling and top-n logprobs.

        Combines non-greedy sampling (top_k=10) with top_n_logprobs to verify that
        the logprobs pipeline works end-to-end when speculative tokens may be
        partially rejected due to sampling randomness.
        """
        test_config = DynamicEngineTestConfig(
            num_requests=0,
            min_prompt_length=4,
            max_prompt_length=8,
            num_tokens_to_generate=8,
            num_speculative_tokens=2,
            materialize_only_last_token_logits=False,
            model_provider="gpt",
        )
        env = self._build_test_env(test_config)

        env.engine.controller.tokenizer.detokenize = lambda tokens, **kw: f"tok_{tokens[0]}"

        # top_n must be >= top_k so the top_k-sampled token is guaranteed to
        # have a higher probability than the least probable token in top_n.
        top_n = 10
        num_requests = 3
        prompt_lengths = [4, 6, 8]
        for i in range(num_requests):
            prompt = torch.randint(
                0, test_config.vocab_size - 1, (prompt_lengths[i],), device='cuda'
            )
            env.engine.add_request(
                request_id=i,
                prompt=prompt,
                sampling_params=SamplingParams(
                    num_tokens_to_generate=8,
                    termination_id=test_config.vocab_size - 1,
                    return_log_probs=True,
                    top_n_logprobs=top_n,
                    top_k=10,
                ),
            )

        finished_requests = []
        while env.engine.has_unfinished_requests():
            res = env.engine.step_modern()
            finished_requests.extend(res["finished_requests"])

        assert len(finished_requests) == num_requests

        for req in finished_requests:
            assert req.status == Status.COMPLETED

            # Top-n logprobs must be present and match token count.
            assert req.generated_top_n_logprobs is not None
            assert len(req.generated_top_n_logprobs) == len(req.generated_tokens)

            for j, top_n_dict in enumerate(req.generated_top_n_logprobs):
                assert isinstance(top_n_dict, dict)
                assert 0 < len(top_n_dict) <= top_n

            # Consistency: selected token's log prob should appear in top-n when the
            # sampled token is among the strict top-n indices. With nearly-tied logits
            # (random models), top-k filtering keeps all ties at the cutoff, so a sampled
            # token can fall outside a separate top-n index list. In that case the
            # selected logprob must still be no worse than the weakest top-n entry.
            if req.generated_log_probs is not None:
                for j, (lp, top_n_dict, token_id) in enumerate(
                    zip(req.generated_log_probs, req.generated_top_n_logprobs, req.generated_tokens)
                ):
                    token_str = env.engine.controller.tokenizer.detokenize([token_id])
                    if token_str in top_n_dict:
                        # Sampled token is in Top N.
                        assert abs(lp - top_n_dict[token_str]) < 0.01, (
                            f"Request {req.request_id}, token {j}: "
                            f"log_prob {lp} vs top-n {top_n_dict[token_str]}"
                        )
                    else:
                        # Sampled token is not in the Top N. It must be a tie.
                        # Check that it is at least as probable as Top N tokens.
                        assert lp + 0.01 >= min(top_n_dict.values()), (
                            f"Request {req.request_id}, token {j}: "
                            f"selected token '{token_str}' log_prob {lp} is worse than "
                            f"top-n minimum {min(top_n_dict.values())}"
                        )

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    def test_speculative_decoding_logprobs_with_rejection(self):
        """Test that log probabilities are correct when speculative tokens are rejected.

        MTP head predicts wrong tokens so every speculative token is rejected.
        Each step emits exactly 1 token (the base model's sample). Verifies:
        1. Log prob count matches generated token count.
        2. Log prob values are near 0.0 (base model assigns logit=100 to correct token).
        3. Prompt log probs count equals prompt_length - 1 when not skipped.
        """
        test_config = DynamicEngineTestConfig(
            num_requests=0,
            min_prompt_length=4,
            max_prompt_length=4,
            num_tokens_to_generate=6,
            num_speculative_tokens=2,
            materialize_only_last_token_logits=False,
            model_provider="gpt",
        )
        env = self._build_test_env(test_config)
        env.engine.controller.tokenizer.detokenize = lambda tokens, **kw: f"tok_{tokens[0]}"

        unwrapped_model = env.engine.controller.inference_wrapped_model.model
        runtime = Counter()
        real_forward = unwrapped_model.forward
        real_mtp = unwrapped_model.compute_mtp_single_step
        real_rewind = env.engine.controller._rewind_kv_cache

        def deterministic_forward(*args, **kwargs):
            tokens = kwargs.get("tokens", args[0] if args else kwargs.get("input_ids"))
            base_logits = real_forward(*args, **kwargs)
            runtime["model-forward"] += 1
            next_toks = (tokens + 1).clamp(max=test_config.vocab_size - 1)
            base_logits.zero_()
            base_logits.scatter_(2, next_toks.unsqueeze(-1), 100.0)
            return base_logits

        def deterministic_mtp_rejection(
            hidden_states, next_token_ids, position_ids, depth, eager=False, cache_key=None
        ):
            hidden_states, logits = real_mtp(
                hidden_states, next_token_ids, position_ids, depth, eager=eager, cache_key=cache_key
            )
            runtime[("mtp-depth", depth)] += 1
            wrong_toks = (next_token_ids + 5).clamp(max=test_config.vocab_size - 1)
            logits.zero_()
            logits.scatter_(2, wrong_toks.transpose(0, 1).unsqueeze(-1), 100.0)
            return hidden_states, logits

        def traced_rewind(accepted_counts_cpu=None):
            decode_count = env.engine.context.num_decode_requests
            counts = (
                accepted_counts_cpu
                if accepted_counts_cpu is not None
                else env.engine.controller._accepted_token_counts_per_request[:decode_count].cpu()
            )
            runtime["rewinds"] += 1
            runtime["rejected-decode-steps"] += int(
                (counts[:decode_count] < test_config.num_speculative_tokens).sum()
            )
            return real_rewind(accepted_counts_cpu)

        unwrapped_model.forward = deterministic_forward
        unwrapped_model.compute_mtp_single_step = deterministic_mtp_rejection
        env.engine.controller._rewind_kv_cache = traced_rewind

        prompt_length = 4
        env.engine.add_request(
            request_id=0,
            prompt=torch.tensor([1, 2, 3, 4], device='cuda'),
            sampling_params=SamplingParams(
                num_tokens_to_generate=6,
                termination_id=test_config.vocab_size - 1,
                return_log_probs=True,
                skip_prompt_log_probs=False,
                top_k=1,
                top_n_logprobs=2,
            ),
        )

        finished_requests = []
        while env.engine.has_unfinished_requests():
            res = env.engine.step_modern()
            finished_requests.extend(res["finished_requests"])

        assert len(finished_requests) == 1
        req = finished_requests[0]
        assert req.status == Status.COMPLETED
        assert (
            len(req.generated_tokens) == 6
        ), f"Expected 6 generated tokens, got {len(req.generated_tokens)}"

        assert req.generated_log_probs is not None
        assert len(req.generated_log_probs) == len(req.generated_tokens), (
            f"Log probs count {len(req.generated_log_probs)} != "
            f"token count {len(req.generated_tokens)}"
        )

        for j, lp in enumerate(req.generated_log_probs):
            assert isinstance(lp, float)
            assert (
                -0.1 < lp <= 0.0
            ), f"Token {j}: expected log prob near 0.0 (high confidence), got {lp}"

        assert req.prompt_log_probs is not None
        assert len(req.prompt_log_probs) == prompt_length - 1, (
            f"Expected {prompt_length - 1} prompt log probs, " f"got {len(req.prompt_log_probs)}"
        )
        assert len(req.generated_top_n_logprobs) == len(req.generated_tokens)
        for token, logprob, top_n in zip(
            req.generated_tokens, req.generated_log_probs, req.generated_top_n_logprobs
        ):
            token_text = env.engine.controller.tokenizer.detokenize([token])
            assert token_text in top_n
            assert top_n[token_text] == pytest.approx(logprob, rel=0, abs=0.01)

        assert runtime["model-forward"] > 0
        assert all(runtime[("mtp-depth", depth)] > 0 for depth in range(2))
        assert runtime["rewinds"] > 0
        assert runtime["rejected-decode-steps"] > 0
        assert int(env.engine._spec_tokens_proposed_per_pos.sum()) > 0
        assert int(env.engine._spec_tokens_accepted_per_pos.sum()) == 0
        assert req.acceptance_step_lengths
        assert set(req.acceptance_step_lengths) == {1}
        assert sum(req.acceptance_step_lengths) == len(req.generated_tokens)

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    @pytest.mark.parametrize("async_sched_mode", list(AsyncScheduleMode))
    def test_speculative_decoding_logprobs_with_stop_word_trim(self, async_sched_mode):
        """Test that log probs are correctly trimmed when a stop word lands
        in the middle of a speculative batch.

        With num_speculative_tokens=2, each step produces up to 3 tokens
        (1 base + 2 speculative). If the stop word is [6] and the engine
        generates [5, 6, 7] in one step, token 7 is truncated. The
        corresponding log prob for token 7 must also be removed so that
        len(generated_log_probs) == len(generated_tokens).

        Args:
            async_sched_mode (AsyncScheduleMode): Scheduling mode under test.
        """
        test_config = DynamicEngineTestConfig(
            num_requests=0,
            min_prompt_length=4,
            max_prompt_length=4,
            num_tokens_to_generate=10,
            num_speculative_tokens=2,
            materialize_only_last_token_logits=False,
            model_provider="gpt",
            async_sched_mode=async_sched_mode,
        )
        env = self._build_test_env(test_config)

        unwrapped_model = env.engine.controller.inference_wrapped_model.model
        hidden_size = unwrapped_model.config.hidden_size

        def mock_deterministic_forward(*args, **kwargs):
            tokens = kwargs.get("tokens", args[0] if args else kwargs.get("input_ids"))
            b, s = tokens.shape
            base_logits = torch.zeros(
                b, s, test_config.vocab_size, device=tokens.device, dtype=torch.bfloat16
            )
            next_toks = (tokens + 1).clamp(max=test_config.vocab_size - 1)
            base_logits.scatter_(2, next_toks.unsqueeze(-1), 100.0)
            env.engine.context.mtp_decoder_hidden_states = torch.zeros(
                s, 1, hidden_size, device=tokens.device, dtype=torch.bfloat16
            )
            return base_logits

        def mock_compute_mtp_single_step(
            hidden_states, next_token_ids, position_ids, depth=None, eager=False, cache_key=None
        ):
            n = hidden_states.size(0)
            pred_toks = (next_token_ids + 1).clamp(max=test_config.vocab_size - 1)
            logits = torch.zeros(
                n, 1, test_config.vocab_size, device=hidden_states.device, dtype=torch.bfloat16
            )
            logits.scatter_(2, pred_toks.transpose(0, 1).unsqueeze(-1), 100.0)
            return hidden_states, logits

        unwrapped_model.forward = mock_deterministic_forward
        unwrapped_model.compute_mtp_single_step = mock_compute_mtp_single_step

        env.engine.add_request(
            request_id=0,
            prompt=torch.tensor([1, 2, 3, 4], device='cuda'),
            sampling_params=SamplingParams(
                num_tokens_to_generate=10,
                termination_id=99,
                detokenize_stop_sequence=True,
                return_log_probs=True,
                top_k=1,
                top_n_logprobs=2,
            ),
        )

        tracked_req = env.engine.get_request(0)
        tracked_req.stop_word_ids = [[6]]

        finished_requests = []
        while env.engine.has_unfinished_requests():
            res = env.engine.step_modern()
            finished_requests.extend(res["finished_requests"])

        finished_req = finished_requests[0]

        assert finished_req.status == Status.COMPLETED
        assert finished_req.generated_tokens == [5, 6]
        assert finished_req.generated_tokens[-1] == 6, (
            f"Expected last token to be stop word 6, "
            f"got {finished_req.generated_tokens[-1]}. "
            f"Full output: {finished_req.generated_tokens}"
        )

        assert (
            finished_req.generated_log_probs is not None
        ), "generated_log_probs is None despite return_log_probs=True"
        assert len(finished_req.generated_log_probs) == len(finished_req.generated_tokens), (
            f"Log probs count {len(finished_req.generated_log_probs)} != "
            f"token count {len(finished_req.generated_tokens)}. "
            f"Log probs were not trimmed after stop word truncation."
        )

        for j, lp in enumerate(finished_req.generated_log_probs):
            assert isinstance(lp, float)
            assert lp <= 0.0, f"Token {j}: log prob {lp} > 0"

        assert finished_req.generated_top_n_logprobs is not None
        assert len(finished_req.generated_top_n_logprobs) == len(finished_req.generated_tokens)

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize(
        "kv_cache_management_mode", ["recompute", "persist"], ids=["recompute", "persist"]
    )
    @torch.inference_mode()
    def test_speculative_decoding_suspend_resume(self, kv_cache_management_mode):
        """Test that suspend/resume preserves speculative decoding correctness.

        Runs 2 requests with speculative decoding, suspends the engine
        mid-generation (after a few decode steps), resumes, and verifies
        all requests complete with the correct token count.

        In 'recompute' mode, the KV cache is discarded on suspend and
        requests are checkpointed and re-prefilled on resume. The engine
        must correctly reconstruct MTP state after re-prefill and continue
        speculative decoding without crashes or token count mismatches.

        In 'persist' mode, the KV cache survives suspend/resume. The MTP
        internal buffers (_sampled_mtp_tokens_cuda, _accepted_tokens_per_request)
        must remain valid across the cycle since requests stay in decode.
        """
        num_tokens_to_generate = 10

        test_config = DynamicEngineTestConfig(
            num_requests=0,
            min_prompt_length=4,
            max_prompt_length=4,
            num_tokens_to_generate=num_tokens_to_generate,
            num_speculative_tokens=2,
            materialize_only_last_token_logits=False,
            model_provider="gpt",
            position_embedding_type="none",
            kv_cache_management_mode=kv_cache_management_mode,
        )

        needs_tms = test_config.static_kv_memory_pointers and kv_cache_management_mode != "persist"
        if needs_tms and not HAVE_TORCH_MEMORY_SAVER:
            pytest.skip("torch_memory_saver required for static pointers + non-persist mode")

        env = self._build_test_env(test_config)
        engine = env.engine

        unwrapped_model = engine.controller.inference_wrapped_model.model

        # Wrap real forward with deterministic logits.
        real_forward = unwrapped_model.forward

        def deterministic_forward(*args, **kwargs):
            logits = real_forward(*args, **kwargs)
            logits.zero_()
            logits[..., 0] = 100.0
            return logits

        real_mtp = unwrapped_model.compute_mtp_single_step

        def deterministic_mtp(
            hidden_states, next_token_ids, position_ids, depth, eager=False, cache_key=None
        ):
            hidden_states, logits = real_mtp(
                hidden_states, next_token_ids, position_ids, depth, eager=eager, cache_key=cache_key
            )
            logits.zero_()
            logits[..., 0] = 100.0
            return hidden_states, logits

        unwrapped_model.forward = deterministic_forward
        unwrapped_model.compute_mtp_single_step = deterministic_mtp

        for i in range(2):
            engine.add_request(
                request_id=i,
                prompt=torch.zeros(4, dtype=torch.int64, device='cuda'),
                sampling_params=SamplingParams(
                    num_tokens_to_generate=num_tokens_to_generate,
                    termination_id=test_config.vocab_size - 1,
                ),
            )

        # Run a few steps to get into decode with speculative tokens in flight.
        for _ in range(3):
            if not engine.has_unfinished_requests():
                break
            engine.step_modern()

        # Suspend mid-generation.
        engine.suspend()

        # Re-attach wrappers: resume rebuilds model state, but our closures
        # still hold the right `real_forward`/`real_mtp` references since the
        # model object itself is not recreated.
        unwrapped_model.forward = deterministic_forward
        unwrapped_model.compute_mtp_single_step = deterministic_mtp

        # Resume.
        engine.resume()

        # Run to completion.
        finished_requests = []
        step_count = 0
        while engine.has_unfinished_requests():
            res = engine.step_modern()
            finished_requests.extend(res["finished_requests"])
            step_count += 1
            assert step_count < 200, "Engine did not converge after resume"

        # In recompute mode, requests are re-prefilled from prompt + generated_tokens.
        # In persist mode, requests continue from where they left off.
        # Either way, all requests must complete.
        for req in finished_requests:
            assert req.status == Status.COMPLETED, f"Request {req.request_id}: status={req.status}"
            assert len(req.generated_tokens) == num_tokens_to_generate, (
                f"Request {req.request_id}: expected {num_tokens_to_generate} "
                f"tokens, got {len(req.generated_tokens)}"
            )
            # All tokens should be 0 (deterministic prediction).
            assert all(t == 0 for t in req.generated_tokens), (
                f"Request {req.request_id}: expected all token 0, " f"got {req.generated_tokens}"
            )
            # A suspend/resume splits the request into segments whose `generated_tokens` and
            # `acceptance_step_lengths` are concatenated by `merge()`. The per-step lengths must
            # still sum to the emitted token count across that boundary, or a client
            # reconstructing acceptance reads a length the request never produced.
            assert sum(req.acceptance_step_lengths) == len(req.generated_tokens), (
                f"Request {req.request_id}: acceptance_step_lengths "
                f"{req.acceptance_step_lengths} sums to {sum(req.acceptance_step_lengths)} "
                f"across {len(record.requests)} segment(s), but the request emitted "
                f"{len(req.generated_tokens)} tokens"
            )

        assert engine.context.active_token_count == 0
        assert engine.context.total_request_count == 0

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize(
        "num_tokens_to_generate", [5, 6, 8, 9], ids=["gen5", "gen6", "gen8", "gen9"]
    )
    @torch.inference_mode()
    def test_speculative_decoding_finish_detection_accuracy(self, num_tokens_to_generate):
        """Verify that requests generate exactly num_tokens_to_generate tokens
        with speculative decoding, even when the requested count does not align
        with 1 + (num_speculative_tokens + 1) * N.

        With num_speculative_tokens=2 and all speculative tokens accepted,
        each decode step commits 3 tokens (2 accepted + 1 new base).
        Token counts of the form 1 + 3*N (i.e. 4, 7, 10 ...) align exactly
        with step boundaries.  Counts in between (5, 6, 8, 9 ...) require
        the engine to correctly detect that the request still needs more
        tokens after a full-acceptance decode step.
        """
        test_config = DynamicEngineTestConfig(
            num_requests=1,
            min_prompt_length=4,
            max_prompt_length=4,
            num_tokens_to_generate=num_tokens_to_generate,
            num_speculative_tokens=2,
            materialize_only_last_token_logits=False,
            model_provider="gpt",
            position_embedding_type="none",
        )
        env = self._build_test_env(test_config)
        unwrapped_model = env.engine.controller.inference_wrapped_model.model

        # Deterministic forward: always predict token 0.
        real_forward = unwrapped_model.forward

        def deterministic_forward(*args, **kwargs):
            logits = real_forward(*args, **kwargs)
            logits.zero_()
            logits[..., 0] = 100.0
            return logits

        # Deterministic MTP: also predict token 0 → all speculative tokens accepted.
        real_mtp = unwrapped_model.compute_mtp_single_step

        def deterministic_mtp(
            hidden_states, next_token_ids, position_ids, depth, eager=False, cache_key=None
        ):
            hidden_states, logits = real_mtp(
                hidden_states, next_token_ids, position_ids, depth, eager=eager, cache_key=cache_key
            )
            logits.zero_()
            logits[..., 0] = 100.0
            return hidden_states, logits

        unwrapped_model.forward = deterministic_forward
        unwrapped_model.compute_mtp_single_step = deterministic_mtp

        env.engine._add_request(env.requests[0])

        while env.engine.has_unfinished_requests():
            env.engine.step_modern()

        req = env.requests[0]
        assert req.status == Status.COMPLETED
        assert len(req.generated_tokens) == num_tokens_to_generate, (
            f"Expected {num_tokens_to_generate} tokens, "
            f"got {len(req.generated_tokens)}: {req.generated_tokens}"
        )

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    def test_speculative_mixed_prefill_decode_heterogeneous_acceptance(self):
        """Test speculative decoding with a mixed prefill/decode batch where
        decode requests have different acceptance outcomes.

        Adds 3 requests staggered so that when the 3rd request is still in
        prefill, the first 2 are in decode with speculative tokens. The base
        model and MTP heads are set up so that:
          - Request 0 (decode): all speculative tokens accepted (MTP agrees with base)
          - Request 1 (decode): all speculative tokens rejected (MTP predicts wrong tokens)
          - Request 2 (prefill): no speculative tokens (still in prefill)

        This exercises the critical decode/prefill indexing boundary in
        _dynamic_step_sample_logits_and_verify_tokens and heterogeneous
        accepted_token_counts in the same batch.
        """
        test_config = DynamicEngineTestConfig(
            num_requests=0,
            min_prompt_length=4,
            max_prompt_length=4,
            num_tokens_to_generate=6,
            num_speculative_tokens=2,
            materialize_only_last_token_logits=False,
            model_provider="gpt",
            position_embedding_type="none",
        )
        env = self._build_test_env(test_config)

        unwrapped_model = env.engine.controller.inference_wrapped_model.model
        hidden_size = unwrapped_model.config.hidden_size

        # Wrap the real forward: run the actual model then overwrite logits
        # deterministically. Token 0 always has high logit.
        real_forward = unwrapped_model.forward

        def deterministic_forward(*args, **kwargs):
            logits = real_forward(*args, **kwargs)
            logits.zero_()
            logits[..., 0] = 100.0
            return logits

        # For MTP: predict token 0 for request 0 (accepted) but token 50
        # for request 1 (rejected, since base predicts token 0).
        # During prefill, no MTP runs, so request 2 is unaffected.
        real_mtp = unwrapped_model.compute_mtp_single_step

        def heterogeneous_mtp(
            hidden_states, next_token_ids, position_ids, depth, eager=False, cache_key=None
        ):
            hidden_states, logits = real_mtp(
                hidden_states, next_token_ids, position_ids, depth, eager=eager, cache_key=cache_key
            )
            n = logits.size(0)
            logits.zero_()
            if n >= 2:
                logits[0, :, 0] = 100.0  # Request 0: accept (token 0)
                logits[1, :, 50] = 100.0  # Request 1: reject (token 50 != base's token 0)
            else:
                logits[:, :, 0] = 100.0  # Single request: accept
            return hidden_states, logits

        unwrapped_model.forward = deterministic_forward
        unwrapped_model.compute_mtp_single_step = heterogeneous_mtp

        # Add request 0 and 1 first, let them start decoding.
        for i in range(2):
            env.engine.add_request(
                request_id=i,
                prompt=torch.zeros(4, dtype=torch.int64, device='cuda'),
                sampling_params=SamplingParams(
                    num_tokens_to_generate=6, termination_id=test_config.vocab_size - 1
                ),
            )

        # Step once to process prefill for requests 0 and 1.
        env.engine.step_modern()

        # Add request 2 while 0 and 1 are in decode → creates mixed batch.
        env.engine.add_request(
            request_id=2,
            prompt=torch.zeros(4, dtype=torch.int64, device='cuda'),
            sampling_params=SamplingParams(
                num_tokens_to_generate=6, termination_id=test_config.vocab_size - 1
            ),
        )

        # Run to completion.
        finished_requests = []
        step_count = 0
        while env.engine.has_unfinished_requests():
            res = env.engine.step_modern()
            finished_requests.extend(res["finished_requests"])
            step_count += 1
            assert step_count < 200, "Engine did not converge"

        assert len(finished_requests) == 3

        for req in finished_requests:
            assert (
                req.status == Status.COMPLETED
            ), f"Request {req.request_id} not completed: {req.status}"
            assert len(req.generated_tokens) == 6, (
                f"Request {req.request_id}: expected 6 tokens, " f"got {len(req.generated_tokens)}"
            )

        # Verify engine state is clean.
        assert env.engine.context.active_token_count == 0
        assert env.engine.context.total_request_count == 0

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    def test_speculative_cuda_graph_warmup_leaves_idle_draft_state(self, monkeypatch):
        """CUDA-graph warmup leaves the speculative state that a completed step leaves.

        Warmup verifies the drafts of dummy decode requests. Every dummy draft is made to match
        its sampled token, so warmup marks them all accepted. The engine must still start with no
        accepted drafts: its first step is prefill-only, replayed on a mixed graph with a padded
        prefill slot, and must run and produce the same greedy tokens as eager execution. Requests
        run one at a time, so no step mixes prefill and decode requests.
        """
        pytest.importorskip("flashinfer")
        from megatron.core.inference.sampling.flashinfer_sampling import FlashInferSampling

        in_warmup = [False]
        real_create_cuda_graphs = DynamicInferenceEngine.create_cuda_graphs

        def create_cuda_graphs(self, *args, **kwargs):
            in_warmup[0] = True
            try:
                return real_create_cuda_graphs(self, *args, **kwargs)
            finally:
                in_warmup[0] = False

        real_sample_speculative = FlashInferSampling.sample_speculative

        def sample_speculative(self, *args, **kwargs):
            tokens = real_sample_speculative(self, *args, **kwargs)
            # Warmup's dummy drafts are token 0: sampling token 0 accepts all of them.
            return torch.zeros_like(tokens) if in_warmup[0] else tokens

        monkeypatch.setattr(DynamicInferenceEngine, "create_cuda_graphs", create_cuda_graphs)
        monkeypatch.setattr(FlashInferSampling, "sample_speculative", sample_speculative)

        def run(num_cuda_graphs):
            test_config = DynamicEngineTestConfig(
                num_requests=4,
                min_prompt_length=8,
                max_prompt_length=24,
                num_tokens_to_generate=8,
                num_speculative_tokens=2,
                materialize_only_last_token_logits=False,
                model_provider="gpt",
                position_embedding_type="none",
                sampling_backend="flashinfer",
                async_sched_mode=AsyncScheduleMode.LEGACY,
                context_max_requests=8,
                num_cuda_graphs=num_cuda_graphs,
                force_build_cuda_graphs=num_cuda_graphs is not None,
                # A fixed two-prefill mixed ladder: a lone prefill fills one of two prefill slots.
                cuda_graph_sizing_distribution=CudaGraphSizingDistribution.LINEAR,
                cuda_graph_mixed_prefill_count=2,
            )
            env = self._build_test_env(test_config)
            controller = env.engine.controller
            context = env.engine.context
            idle_state = (
                controller._accepted_tokens_per_request.clone(),
                controller._accepted_token_counts_per_request.clone(),
            )
            steps = []
            real_init = context.initialize_attention_state

            def initialize_attention_state(*args, **kwargs):
                out = real_init(*args, **kwargs)
                steps.append(
                    (
                        context.num_prefill_requests,
                        context.num_decode_requests,
                        context.using_cuda_graph_this_step(),
                        context.padded_batch_dimensions.prefill_req_count,
                    )
                )
                return out

            context.initialize_attention_state = initialize_attention_state
            # One request at a time: its first step is a lone prefill, the rest decode-only.
            for request in env.requests:
                request.sampling_params.top_k = 1
                env.engine._add_request(request)
                request.state = "pending"
                self._run_step(env)
                if len(steps) == 1:
                    # The state a completed step leaves equals the state warmup left.
                    assert torch.equal(controller._accepted_tokens_per_request, idle_state[0])
                    assert torch.equal(controller._accepted_token_counts_per_request, idle_state[1])
                while env.engine.has_unfinished_requests():
                    self._run_step(env)
            assert all(request.status == Status.COMPLETED for request in env.requests)
            return (
                idle_state,
                steps[0],
                [list(request.generated_tokens) for request in env.requests],
            )

        (accepted, counts), first_step, graphed_tokens = run(num_cuda_graphs=4)
        assert (accepted == -1).all() and (counts == 0).all()
        num_prefill, num_decode, graphed, padded_prefill = first_step
        assert (num_prefill, num_decode, graphed) == (1, 0, True)
        assert padded_prefill > num_prefill

        _, _, eager_tokens = run(num_cuda_graphs=None)
        assert graphed_tokens == eager_tokens

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    def test_speculative_logprobs_alignment_under_length_truncation(self):
        """Test that log probs count matches generated_tokens when speculative
        tokens are trimmed by num_tokens_to_generate (not by stop words).

        With num_speculative_tokens=2, each step emits up to 3 tokens.
        num_tokens_to_generate=5 is not divisible by 3, so the final step
        must truncate 1 token. The log probs for that discarded token must
        also be excluded.
        """
        test_config = DynamicEngineTestConfig(
            num_requests=0,
            min_prompt_length=4,
            max_prompt_length=4,
            num_tokens_to_generate=5,
            num_speculative_tokens=2,
            materialize_only_last_token_logits=False,
            model_provider="gpt",
            position_embedding_type="none",
        )
        env = self._build_test_env(test_config)

        unwrapped_model = env.engine.controller.inference_wrapped_model.model
        hidden_size = unwrapped_model.config.hidden_size

        real_forward = unwrapped_model.forward

        def deterministic_forward(*args, **kwargs):
            logits = real_forward(*args, **kwargs)
            logits.zero_()
            logits[..., 0] = 100.0
            return logits

        real_mtp = unwrapped_model.compute_mtp_single_step

        def deterministic_mtp(
            hidden_states, next_token_ids, position_ids, depth, eager=False, cache_key=None
        ):
            hidden_states, logits = real_mtp(
                hidden_states, next_token_ids, position_ids, depth, eager=eager, cache_key=cache_key
            )
            logits.zero_()
            logits[..., 0] = 100.0
            return hidden_states, logits

        unwrapped_model.forward = deterministic_forward
        unwrapped_model.compute_mtp_single_step = deterministic_mtp

        env.engine.add_request(
            request_id=0,
            prompt=torch.zeros(4, dtype=torch.int64, device='cuda'),
            sampling_params=SamplingParams(
                num_tokens_to_generate=5,
                termination_id=test_config.vocab_size - 1,
                return_log_probs=True,
                skip_prompt_log_probs=True,
                top_k=1,
            ),
        )

        finished_requests = []
        while env.engine.has_unfinished_requests():
            res = env.engine.step_modern()
            finished_requests.extend(res["finished_requests"])

        assert len(finished_requests) == 1
        req = finished_requests[0]

        assert req.status == Status.COMPLETED
        assert len(req.generated_tokens) == 5, f"Expected 5 tokens, got {len(req.generated_tokens)}"

        # This is the critical assertion: log probs must align with tokens
        # even when the final speculative batch was length-truncated.
        assert req.generated_log_probs is not None
        assert len(req.generated_log_probs) == len(req.generated_tokens), (
            f"Log probs count {len(req.generated_log_probs)} != "
            f"token count {len(req.generated_tokens)}. "
            f"Log probs were not trimmed when length truncation discarded "
            f"speculative tokens."
        )

        for j, lp in enumerate(req.generated_log_probs):
            assert isinstance(lp, float)
            assert -0.1 < lp <= 0.0, f"Token {j}: expected log prob near 0.0, got {lp}"

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize(
        "rejection_mode",
        ["all_accepted", "all_rejected", "partial"],
        ids=["accept_all", "reject_all", "partial_reject"],
    )
    @pytest.mark.parametrize("mamba_replay_ssm", [False, True], ids=["baseline", "replay"])
    @torch.inference_mode()
    def test_speculative_decoding_mamba_hybrid(self, rejection_mode, mamba_replay_ssm):
        """Test speculative decoding with a Mamba hybrid model.

        Exercises the intermediate Mamba state commit/rewind path with
        speculative tokens under three acceptance scenarios:
          - all_accepted: all speculative tokens match the base model, no rewind
          - all_rejected: MTP predicts wrong tokens, full rewind every step
          - partial: first speculative token accepted, second rejected

        The rewind path (text_generation_controller._rewind_kv_cache) indexes
        into mamba_intermediate_{conv,ssm}_states using accepted_token_counts
        to restore the correct Mamba state. This test verifies that state is
        not corrupted across multiple rewind cycles and that the model produces
        the correct number of tokens.

        Two requests run simultaneously to exercise batched rewind indexing
        where mamba_metadata.request_to_mamba_state_idx differs per request.
        """
        skip_if_mamba_sequence_packing_not_available("hybrid")

        num_tokens_to_generate = 8
        test_config = DynamicEngineTestConfig(
            num_requests=0,
            min_prompt_length=4,
            max_prompt_length=4,
            num_tokens_to_generate=num_tokens_to_generate,
            num_speculative_tokens=2,
            mamba_replay_ssm=mamba_replay_ssm,
            # Small buffer so multiple flush cycles happen within 8 generated tokens.
            mamba_replay_buffer_len=4,
            materialize_only_last_token_logits=False,
            model_provider="hybrid",
        )
        env = self._build_test_env(test_config)

        unwrapped_model = env.engine.controller.inference_wrapped_model.model

        # Wrap real forward: run real Mamba layers (conv/SSM state updates)
        # then substitute deterministic logits.
        real_forward = unwrapped_model.forward

        def deterministic_forward(*args, **kwargs):
            logits = real_forward(*args, **kwargs)
            # Base model always predicts token 0.
            logits.zero_()
            logits[..., 0] = 100.0
            return logits

        real_mtp = unwrapped_model.compute_mtp_single_step

        def mtp_with_rejection(
            hidden_states, next_token_ids, position_ids, depth, eager=False, cache_key=None
        ):
            # Run real MTP to exercise Mamba intermediate state saving.
            hidden_states, logits = real_mtp(
                hidden_states, next_token_ids, position_ids, depth, eager=eager, cache_key=cache_key
            )
            logits.zero_()
            if rejection_mode == "all_accepted":
                # Predict token 0 (same as base) → accepted.
                logits[..., 0] = 100.0
            elif rejection_mode == "all_rejected":
                # Predict token 50 (differs from base's token 0) → rejected.
                # Forces full rewind of Mamba intermediate states every step.
                logits[..., 50] = 100.0
            else:
                # partial: depth 0 accepted (token 0), depth 1 rejected (token 50).
                # This exercises the rewind to an intermediate depth, verifying
                # that mamba_intermediate_states[accepted_count] is correct.
                if depth == 0:
                    logits[..., 0] = 100.0
                else:
                    logits[..., 50] = 100.0
            return hidden_states, logits

        unwrapped_model.forward = deterministic_forward
        unwrapped_model.compute_mtp_single_step = mtp_with_rejection

        # Add 2 requests to exercise batched Mamba state indexing.
        for i in range(2):
            env.engine.add_request(
                request_id=i,
                prompt=torch.zeros(4, dtype=torch.int64, device='cuda'),
                sampling_params=SamplingParams(
                    num_tokens_to_generate=num_tokens_to_generate,
                    termination_id=test_config.vocab_size - 1,
                ),
            )

        finished_requests = []
        step_count = 0
        while env.engine.has_unfinished_requests():
            res = env.engine.step_modern()
            finished_requests.extend(res["finished_requests"])
            step_count += 1
            assert step_count < 200, "Engine did not converge"

        assert len(finished_requests) == 2

        for req in finished_requests:
            assert req.status == Status.COMPLETED, f"Request {req.request_id}: status={req.status}"
            assert len(req.generated_tokens) == num_tokens_to_generate, (
                f"Request {req.request_id}: expected {num_tokens_to_generate} "
                f"tokens, got {len(req.generated_tokens)}"
            )
            # All tokens should be 0 (deterministic base model prediction).
            assert all(t == 0 for t in req.generated_tokens), (
                f"Request {req.request_id}: expected all token 0, " f"got {req.generated_tokens}"
            )

        # Verify engine state is clean.
        assert env.engine.context.active_token_count == 0
        assert env.engine.context.total_request_count == 0

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    def test_kill_and_resume(self) -> None:
        """Kill an engine mid-decode; a fresh engine resumes every call through its preparer from
        the snapshot of the live calls and the stager's finished ones. Finished calls are served at
        admission with the banked payload and provenance; cut calls continue from the banked token
        to the original budget and merge into one generation that enters the new epoch at the cut
        and counts the kill as one eviction. Both reach the stager and the ledger under the new
        admission's clean params."""
        config = DynamicEngineTestConfig(
            num_requests=8,
            num_tokens_to_generate=16,
            use_fixed_output_lengths=True,  # random budgets spread the finish times
            return_log_probs=True,
            skip_prompt_log_probs=False,
            top_n_logprobs=2,
            materialize_only_last_token_logits=False,
            top_k=1,
        )
        env = self._build_test_env(config)
        prompts = {r.request_id: r.prompt_tokens.tolist() for r in env.requests}
        call_ids = {r.request_id: f"call-{r.request_id}" for r in env.requests}

        def wire_and_submit(engine, epoch, resumes):
            """The wiring a framework performs, with a preparer handing back durable prefixes by
            call id, then the coordinator path: rank 0 prepares every frame and every rank admits.
            """
            engine.use_coordinator = engine.is_mp_coordinator = True
            engine.socket_for_receiving_requests = mock.MagicMock()
            engine.payload_stager = _RecordingStager()
            engine.local_metadata_ledger_enabled = True
            engine._generation_epoch = epoch

            def prepare_prompt(prompt, *, offload_params=None):
                resumed = resumes.pop(offload_params["call_id"], None)
                if resumed is not None:
                    offload_params = {**offload_params, RESUMED_GENERATION_FIELD: resumed.to_wire()}
                return RequestPromptPreparationResult(prompt=prompt, offload_params=offload_params)

            engine.prompt_preparer = types.SimpleNamespace(prepare_prompt=prepare_prompt)

            async def submit():  # on the engine loop, where the coordinator path admits
                futures = {}
                for r in env.requests:
                    params = SamplingParams.deserialize(r.sampling_params.serialize())
                    message = _submit_request_message(
                        r.request_id,
                        params.serialize(),
                        prompts[r.request_id],
                        {"call_id": call_ids[r.request_id]},
                    )
                    prepared = engine._prepare_submit_request_message(message)
                    futures[r.request_id] = engine.add_request(
                        r.request_id,
                        msgpack.unpackb(prepared[1], raw=False),
                        params,
                        offload_params=msgpack.unpackb(prepared[3], raw=False),
                    )
                return futures

            return engine._loop.run_until_complete(submit())

        def snapshot(engine):
            return engine._loop.run_until_complete(engine.snapshot_live_requests())

        def drain(engine):  # the stager's writes return, as shutdown waits for them
            engine._loop.run_until_complete(engine._drain_staging_tasks())

        engine = env.engine
        wire_and_submit(engine, epoch=3, resumes={})
        for _ in range(1000):  # step until some calls finished and some are still in flight
            self._run_step(env)
            if engine.local_metadata_ledger and engine.requests:
                break
        assert engine.local_metadata_ledger and engine.requests, "test setup: population not mixed"

        # THE KILL. What survives: the stager's finished payloads and the framework's snapshot of
        # the live calls; together they cover every call exactly once.
        drain(engine)
        snapshots = snapshot(engine)
        banked = {
            params["call_id"]: (payload, telemetry, True)
            for payload, telemetry, params in engine.payload_stager.by_uid.values()
        }
        live = {
            s.offload_params["call_id"]: (s.payload, s.record, s.record.finish_reason is not None)
            for s in snapshots
        }
        assert set(banked) | set(live) == set(call_ids.values()) and not set(banked) & set(live)
        truth = {**banked, **live}
        # A live call resumes from its snapshot; a finished one from the payload and record the
        # stager holds, the engine's stamps copied as they are.
        resumes = {
            s.offload_params["call_id"]: ResumedGeneration.from_snapshot(s) for s in snapshots
        }
        for call_id, (payload, telemetry, _) in banked.items():
            resumes[call_id] = ResumedGeneration(
                payload.generated_token_ids,
                telemetry.num_tokens_to_generate,
                payload.generated_log_probs,
                payload.prompt_log_probs,
                policy_epoch=telemetry.policy_epoch,
                kv_cache_epoch=telemetry.kv_cache_epoch,
                num_evictions=telemetry.num_evictions,
                finish_reason=telemetry.finish_reason,
                prompt_top_n_logprobs=payload.prompt_top_n_logprobs,
                generated_top_n_logprobs=payload.generated_top_n_logprobs,
                acceptance_step_lengths=payload.acceptance_step_lengths,
                routing_indices=payload.routing_indices,
            )

        # RESTART: a fresh engine; the framework's preparer hands back the durable prefixes.
        restarted = self._build_test_env(config)
        engine = restarted.engine
        futures = wire_and_submit(engine, epoch=4, resumes=resumes)
        assert resumes == {}  # every call resumed something
        for request_id, future in futures.items():
            assert future.done() is truth[call_ids[request_id]][2]  # served iff it had finished
        while engine.has_unfinished_requests():
            self._run_step(restarted)
        drain(engine)
        assert snapshot(engine) == []

        by_call = {
            params["call_id"]: (uid, payload, telemetry)
            for uid, (payload, telemetry, params) in engine.payload_stager.by_uid.items()
        }
        for r in env.requests:
            call_id, prompt = call_ids[r.request_id], prompts[r.request_id]
            bank, bank_telemetry, served = truth[call_id]
            uid, payload, telemetry = by_call[call_id]
            cut = len(prompt) + len(bank.generated_token_ids) - 1
            # The banked tokens lead a payload that runs to the budget. A served generation keeps
            # the banked provenance; a cut one enters epoch 4 at the cut, is prefilled under it,
            # and counts the kill as one eviction.
            assert payload.prompt_tokens.tolist() == prompt
            assert payload.prompt_log_probs == bank.prompt_log_probs
            assert payload.prompt_top_n_logprobs == bank.prompt_top_n_logprobs
            assert payload.generated_token_ids[: cut + 1 - len(prompt)] == bank.generated_token_ids
            assert payload.generated_log_probs[: cut + 1 - len(prompt)] == bank.generated_log_probs
            assert (
                payload.generated_top_n_logprobs[: cut + 1 - len(prompt)]
                == bank.generated_top_n_logprobs
            )
            assert (
                len(payload.generated_token_ids)
                == len(payload.generated_log_probs)
                == len(payload.generated_top_n_logprobs)
                == r.sampling_params.num_tokens_to_generate
            )
            assert futures[r.request_id].result().generated_tokens == payload.generated_token_ids
            # Every call runs to its budget: a served one keeps the reason it saved, a cut one
            # earns the same one again.
            continued = FinishedRequestRecord(
                [*bank_telemetry.policy_epoch, (cut, 4)],
                [(0, 4)],
                bank_telemetry.num_evictions + 1,
                bank_telemetry.num_tokens_to_generate,
                "length",
            )
            assert telemetry == (bank_telemetry if served else continued)
            assert telemetry.finish_reason == "length"
            assert engine.local_metadata_ledger[uid] == telemetry
            assert engine.payload_stager.by_uid[uid][2] == {"call_id": call_id}


@pytest.mark.internal
@pytest.mark.skipif(not HAVE_FLA, reason="FLA is not installed.")
@pytest.mark.skipif(
    not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
)
class TestGDNDynamicInferenceEngine(DynamicInferenceEngineTestBase):
    """Exercise GDN through the production scheduler and local CUDA graphs."""

    @classmethod
    def setup_class(cls):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            expert_model_parallel_size=1,
            expert_tensor_parallel_size=1,
        )

    @classmethod
    def teardown_class(cls):
        delete_cuda_graphs()
        reset_rounder()
        Utils.destroy_model_parallel()

    @staticmethod
    def _generated_tokens(env):
        return [list(request.generated_tokens) for request in env.requests]

    def test_cuda_graph_parity(self):
        common = dict(
            model_provider="hybrid",
            ssm_mixer="gdn",
            num_requests=4,
            min_prompt_length=8,
            max_prompt_length=8,
            num_tokens_to_generate=8,
            num_gap_steps=0,
            top_k=1,
            context_max_requests=32,
            use_cuda_graphs_for_non_decode_steps=True,
        )
        eager = self._run_test(**common, num_cuda_graphs=None)
        graphed = self._run_test(
            **common,
            num_cuda_graphs=3,
            force_build_cuda_graphs=True,
            inference_cuda_graph_scope=InferenceCudaGraphScope.block,
        )

        model = graphed.engine.controller.inference_wrapped_model.model
        assert model.cudagraph_manager.cudagraph_runners
        assert self._generated_tokens(graphed) == self._generated_tokens(eager)

    def test_scheduling_invariance(self):
        """Staggered admission must not change per-request greedy output."""
        common = dict(
            model_provider="hybrid",
            ssm_mixer="gdn",
            num_requests=4,
            min_prompt_length=8,
            max_prompt_length=8,
            num_tokens_to_generate=8,
            top_k=1,
            context_max_requests=32,
            num_cuda_graphs=None,
        )
        dense = self._run_test(**common, num_gap_steps=0)
        staggered = self._run_test(**common, num_gap_steps=3)

        assert self._generated_tokens(staggered) == self._generated_tokens(dense)
