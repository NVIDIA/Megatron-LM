# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import copy
import hashlib
import itertools
import math
import struct
import time
import uuid
import warnings
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, List, Optional, Protocol, Tuple, Union

import numpy as np
import torch

from megatron.core.inference import media_preprocessing
from megatron.core.inference.config import ImageProcessingConfig, VideoProcessingConfig
from megatron.core.inference.sampling_params import SamplingParams
from megatron.core.inference.utils import detokenize_tokens
from megatron.core.utils import experimental_api, nvtx_range_pop, nvtx_range_push


def serialize_tensor(tensor: torch.Tensor) -> Dict[str, Any]:
    """Serialize a tensor as contiguous binary data.

    Args:
        tensor (Tensor): Tensor.

    Returns:
        Dictionary containing dtype, shape, and raw bytes.
    """
    tensor_cpu = tensor.detach().contiguous().cpu()
    tensor_bytes = tensor_cpu.reshape(-1).view(torch.uint8).numpy().tobytes()
    return {"dtype": str(tensor_cpu.dtype), "shape": list(tensor_cpu.shape), "data": tensor_bytes}


def deserialize_tensor(tensor_data: Any) -> torch.Tensor:
    """Deserialize binary tensor data or the legacy nested-list representation.

    Args:
        tensor_data: Binary tensor dictionary or legacy nested list.

    Returns:
        (Tensor) Tensor.
    """
    if not isinstance(tensor_data, dict):
        return torch.tensor(tensor_data)

    required_fields = {"dtype", "shape", "data"}
    if set(tensor_data) != required_fields:
        raise ValueError(
            "Serialized tensor must contain exactly dtype, shape, and data; "
            f"got {sorted(tensor_data)}."
        )
    dtype_name = tensor_data["dtype"]
    if not isinstance(dtype_name, str):
        raise TypeError("Serialized tensor dtype must be a string.")
    dtype = getattr(torch, dtype_name.removeprefix("torch."), None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"Unsupported serialized tensor dtype {dtype_name!r}.")

    serialized_shape = tensor_data["shape"]
    if not isinstance(serialized_shape, (list, tuple)):
        raise TypeError("Serialized tensor shape must be a list or tuple of integers.")
    if any(not isinstance(dim, int) or isinstance(dim, bool) for dim in serialized_shape):
        raise TypeError("Serialized tensor shape must contain only integers.")
    shape = tuple(serialized_shape)
    if any(dim < 0 for dim in shape):
        raise ValueError(f"Serialized tensor shape must be non-negative, got {shape}.")
    raw_data = tensor_data["data"]
    if not isinstance(raw_data, (bytes, bytearray)):
        raise TypeError("Serialized tensor data must be bytes.")

    expected_bytes = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
    if len(raw_data) != expected_bytes:
        raise ValueError(
            f"Serialized tensor has {len(raw_data)} bytes, expected {expected_bytes} "
            f"for shape {shape} and dtype {dtype}."
        )
    if expected_bytes == 0:
        return torch.empty(shape, dtype=dtype)
    return torch.frombuffer(bytearray(raw_data), dtype=dtype).reshape(shape).clone()


def serialize_ndarray(arr: np.ndarray) -> dict:
    """Serialize numpy array to a JSON-compatible dict.

    The shape travels with the data: `tolist()` of an empty array, e.g. `(0, layers, topk)`
    routing, is `[]`, which alone reads back as shape `(0,)`.
    """
    return {"data": arr.tolist(), "dtype": str(arr.dtype), "shape": list(arr.shape)}


def deserialize_ndarray(obj: dict) -> np.ndarray:
    """Deserialize numpy array from dict."""
    arr = np.array(obj["data"], dtype=np.dtype(obj["dtype"]))
    if "shape" in obj:  # Absent from dicts serialized before the shape was recorded.
        arr = arr.reshape(obj["shape"])
    return arr


_NUMPY_SCALAR_TYPES = (np.bool_, np.integer, np.floating)


def _serialize_inference_value(value: Any) -> Any:
    """Recursively convert supported inference values to msgpack-safe values."""
    if isinstance(value, _NUMPY_SCALAR_TYPES):
        value = value.item()
    if isinstance(value, torch.Tensor):
        return ("tensor", serialize_tensor(value))
    if isinstance(value, np.ndarray):
        return ("ndarray", serialize_ndarray(value))
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise TypeError(
                f"Cannot serialize inference dictionary with non-string keys: {value!r}"
            )
        return {key: _serialize_inference_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return ("list", [_serialize_inference_value(item) for item in value])
    if isinstance(value, tuple):
        return ("tuple", [_serialize_inference_value(item) for item in value])
    if isinstance(value, bytearray):
        return bytes(value)
    if value is None or isinstance(value, (bool, float, str, bytes)):
        return value
    if isinstance(value, int):
        if -(1 << 63) <= value < (1 << 64):
            return value
        raise OverflowError(
            f"Cannot serialize integer outside MessagePack's 64-bit range: {value!r}"
        )
    raise TypeError(f"Cannot serialize inference value: {value!r}")


def _deserialize_inference_value(value: Any) -> Any:
    """Reverse :func:`_serialize_inference_value` recursively."""
    if isinstance(value, (torch.Tensor, np.ndarray)):
        return value
    if isinstance(value, (list, tuple)) and len(value) == 2:
        value_type, payload = value
        if value_type == "tensor":
            return deserialize_tensor(payload)
        if value_type == "ndarray":
            return deserialize_ndarray(payload)
        if value_type == "list":
            return [_deserialize_inference_value(item) for item in payload]
        if value_type == "tuple":
            return tuple(_deserialize_inference_value(item) for item in payload)
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise TypeError(
                f"Cannot deserialize inference dictionary with non-string keys: {value!r}"
            )
        return {key: _deserialize_inference_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_deserialize_inference_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_deserialize_inference_value(item) for item in value)
    if isinstance(value, bytearray):
        return bytes(value)
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return value
    raise TypeError(f"Cannot deserialize inference value: {value!r}")


def normalize_media_cache_keychain(value: Any) -> Optional[Tuple[str, ...]]:
    """Validate and normalize a media cache keychain received over the wire."""
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or any(not isinstance(item, str) for item in value):
        raise ValueError("media_hash_keychain must be a list or tuple of strings")
    return tuple(value)


def _normalize_raw_media_items(modality_data: Any) -> Optional[List[bytes]]:
    """Normalize supported raw-media input formats into list[bytes]."""
    if isinstance(modality_data, (bytes, bytearray)):
        return [bytes(modality_data)]
    if isinstance(modality_data, list):
        if any(not isinstance(item, (bytes, bytearray)) for item in modality_data):
            raise TypeError("Raw media lists must contain only bytes or bytearray values.")
        return [bytes(item) for item in modality_data]
    return None


def _update_hash_payload(hash_obj, tag: bytes, payload: Any) -> None:
    """Write one type-tagged, length-delimited payload."""
    hash_obj.update(tag)
    hash_obj.update(len(payload).to_bytes(8, "big"))
    hash_obj.update(payload)


def update_hash_with_bytes(hash_obj, byte_data: bytes | bytearray):
    """
    Update the hash for data in the form of raw bytes.
    """
    byte_data = bytes(byte_data)
    _update_hash_payload(hash_obj, b"B", byte_data)
    return hash_obj


def update_hash_with_tensor(hash_obj, tensor_data: torch.Tensor):
    """
    Update the hash for data in the form of a Tensor.
    """
    tensor = tensor_data.detach().contiguous().cpu()
    hash_obj.update(b"T")
    _update_hash_payload(hash_obj, b"D", str(tensor.dtype).encode())
    _update_hash_payload(hash_obj, b"H", repr(tuple(tensor.shape)).encode())
    # Viewing a flattened tensor as uint8 works for dtypes such as
    # bfloat16 that NumPy cannot represent directly.
    tensor_bytes = tensor.reshape(-1).view(torch.uint8).numpy()
    _update_hash_payload(hash_obj, b"V", tensor_bytes)
    return hash_obj


def update_hash_with_ndarray(hash_obj, array_data: np.ndarray):
    """Update the hash from a contiguous NumPy array."""
    array = np.ascontiguousarray(array_data)
    hash_obj.update(b"A")
    _update_hash_payload(hash_obj, b"D", str(array.dtype).encode())
    _update_hash_payload(hash_obj, b"H", repr(tuple(array.shape)).encode())
    _update_hash_payload(hash_obj, b"V", array.view(np.uint8).reshape(-1))
    return hash_obj


def update_inference_hash(hash_obj, data: Any):
    """Update a hash from canonical, type-tagged inference data.

    Supported values are ``None``, booleans, integers, floats, strings, bytes,
    tensors, lists, tuples, and dictionaries with string keys. Unsupported
    values raise ``TypeError`` rather than relying on a potentially unstable
    string representation.
    """
    if isinstance(data, _NUMPY_SCALAR_TYPES):
        data = data.item()
    if isinstance(data, dict):
        if any(not isinstance(key, str) for key in data):
            raise TypeError(f"Cannot hash inference dictionary with non-string keys: {data!r}")
        hash_obj.update(b"M")
        hash_obj.update(len(data).to_bytes(8, "big"))
        for key, val in sorted(data.items()):
            update_inference_hash(hash_obj, key)
            update_inference_hash(hash_obj, val)
    elif isinstance(data, list):
        hash_obj.update(b"L")
        hash_obj.update(len(data).to_bytes(8, "big"))
        for item in data:
            update_inference_hash(hash_obj, item)
    elif isinstance(data, tuple):
        hash_obj.update(b"U")
        hash_obj.update(len(data).to_bytes(8, "big"))
        for item in data:
            update_inference_hash(hash_obj, item)
    elif data is None:
        hash_obj.update(b"N")
    elif isinstance(data, bool):
        hash_obj.update(b"B\x01" if data else b"B\x00")
    elif isinstance(data, int):
        _update_hash_payload(hash_obj, b"I", str(data).encode())
    elif isinstance(data, float):
        _update_hash_payload(hash_obj, b"F", struct.pack(">d", data))
    elif isinstance(data, str):
        _update_hash_payload(hash_obj, b"S", data.encode())
    elif isinstance(data, torch.Tensor):
        update_hash_with_tensor(hash_obj, data)
    elif isinstance(data, np.ndarray):
        update_hash_with_ndarray(hash_obj, data)
    elif isinstance(data, (bytes, bytearray)):
        update_hash_with_bytes(hash_obj, data)
    else:
        raise TypeError(f"Cannot hash inference value: {data!r}")

    return hash_obj


def compute_media_cache_key(modality: str, modality_data: Any) -> str:
    """Compute a media content key for one modality payload."""
    if not isinstance(modality, str) or not modality:
        raise ValueError("modality must be a non-empty string.")
    # Compute a cumulative hash.
    media_hash = hashlib.sha256()
    media_hash.update(b"megatron-inference-multimodal-hash")
    media_hash.update(modality.encode())
    update_inference_hash(media_hash, modality_data)
    return media_hash.hexdigest()


def compute_media_hash_keychain(
    modality: str, modality_data_batch: Sequence[Any]
) -> tuple[str, ...]:
    """Compute a tuple of media content keys for entries in a multimodal batch."""
    return tuple(compute_media_cache_key(modality, entry) for entry in modality_data_batch)


_PER_ITEM_MEDIA_KEYS = ("num_tiles", "num_frames", "video_frame_indices", "video_fps")


def split_packed_media_items(media_inputs: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Split packed image or video tensors into one dict per image or video.

    Static tiling packs ``imgs`` as ``[sum(num_tiles), ...]``. Dynamic resolution packs it as
    ``[1, total_patches, ...]`` with one ``imgs_sizes`` row per frame, so patches split by area.
    """
    imgs = media_inputs.get("imgs")
    imgs_sizes = media_inputs.get("imgs_sizes")
    num_tiles = media_inputs.get("num_tiles")
    if not isinstance(imgs, torch.Tensor) or (imgs_sizes is None and num_tiles is None):
        return [media_inputs]

    if imgs_sizes is None:
        rows_per_item, total_rows = num_tiles.tolist(), imgs.shape[0]
    else:
        num_frames = media_inputs.get("num_frames")
        rows_per_item = num_frames.tolist() if num_frames is not None else [1] * len(imgs_sizes)
        total_rows = len(imgs_sizes)
    if len(rows_per_item) == 1:
        return [media_inputs]
    if sum(rows_per_item) != total_rows:
        raise ValueError(f"Packed media items {rows_per_item} do not partition {total_rows} rows.")

    row_ends = list(itertools.accumulate(rows_per_item))
    row_starts = [end - count for end, count in zip(row_ends, rows_per_item)]
    if imgs_sizes is None:
        imgs_per_item = imgs.split(rows_per_item, dim=0)
    else:
        areas = (imgs_sizes[:, 0] * imgs_sizes[:, 1]).tolist()
        patch_area, remainder = divmod(sum(areas), imgs.shape[1])
        if remainder or patch_area == 0 or any(area % patch_area for area in areas):
            raise ValueError(f"Cannot split {imgs.shape[1]} patches by image areas {areas}.")
        patches = [area // patch_area for area in areas]
        patches_per_item = [sum(patches[start:end]) for start, end in zip(row_starts, row_ends)]
        imgs_per_item = imgs.split(patches_per_item, dim=1)

    items = []
    for index, item_imgs in enumerate(imgs_per_item):
        item = {**media_inputs, "imgs": item_imgs}
        if imgs_sizes is not None:
            item["imgs_sizes"] = imgs_sizes[row_starts[index] : row_ends[index]]
        for key in _PER_ITEM_MEDIA_KEYS:
            if media_inputs.get(key) is not None:
                item[key] = media_inputs[key][index : index + 1]
        items.append(item)
    return items


def salt_media_keychain_with_properties(
    media_keychain: Sequence[str], media_inputs: Dict[str, Any]
) -> Tuple[str, ...]:
    """Salt each media hash with its own item's preprocessed properties, excluding the pixels."""
    items = split_packed_media_items(media_inputs)
    if len(items) != len(media_keychain):
        return tuple(media_keychain)
    salted_keychain = []
    for media_hash, item in zip(media_keychain, items):
        salted_hash = hashlib.sha256()
        update_inference_hash(salted_hash, media_hash)
        update_inference_hash(salted_hash, {k: v for k, v in item.items() if k != "imgs"})
        salted_keychain.append(salted_hash.hexdigest())
    return tuple(salted_keychain)


@dataclass(frozen=True)
class _PreparedMultimodalData:
    """Multimodal wire data whose content identity has already been computed."""

    serialized: Dict[str, Any]


def prepare_multimodal_data(multi_modal_data: Any) -> Optional[_PreparedMultimodalData]:
    """Serialize and hash media once for reuse across equivalent submissions."""
    serialized = serialize_multimodal_data(multi_modal_data)
    return _PreparedMultimodalData(serialized) if serialized is not None else None


def serialize_multimodal_data(multi_modal_data: Any) -> Optional[Dict[str, Any]]:
    """Serialize one request's vLLM-style multimodal dictionary.

    Supported modalities:

    Images:
        ``"image"`` accepts raw image bytes, a list of raw image bytes, or a
        preprocessed tensor dictionary containing ``imgs`` / ``imgs_sizes``
        or ``imgs`` / ``num_tiles``.
    Video:
        ``"video"`` accepts raw video bytes, a list of raw video bytes, or a
        preprocessed tensor dictionary containing ``imgs``, ``imgs_sizes``,
        and ``num_frames``. Preprocessed video dictionaries may also include
        ``video_frame_indices`` and ``video_fps`` timing metadata.
    Audio:
        Audio does not yet have any supported data preprocessing or modeling
        formats.

    ``"expandable_token_ids"`` optionally lists the compact media token IDs the engine
    expands, which the client collapses when hashing the prompt for routing.
    """
    if multi_modal_data is None:
        return None
    if isinstance(multi_modal_data, _PreparedMultimodalData):
        # If choices n > 1, reuse the serialized payload without re-hashing or
        # converting tensors. Return an isolated structure so callers cannot
        # mutate the prepared payload or its cache identity.
        return copy.deepcopy(multi_modal_data.serialized)
    if not isinstance(multi_modal_data, dict):
        raise TypeError(f"multi_modal_data must be a dict or None, got {type(multi_modal_data)}.")

    unsupported = set(multi_modal_data) - {
        "image",
        "video",
        "media_tokens_preexpanded",
        "expandable_token_ids",
    }
    if "media_hash_keychain" in unsupported:
        raise ValueError(
            "multi_modal_data['media_hash_keychain'] is internal and must not be "
            "provided; media identity is computed automatically."
        )
    if unsupported:
        raise NotImplementedError(
            f"Unsupported multimodal modalities: {sorted(unsupported)}; "
            "supported modalities are 'image' and 'video'."
        )
    # TODO(@cspades): Allow multiple modalities in a single model input request.
    if multi_modal_data.get("image") is not None and multi_modal_data.get("video") is not None:
        raise NotImplementedError(
            "Mixing image and video inputs in one inference request is not supported."
        )
    modality = "video" if multi_modal_data.get("video") is not None else "image"
    modality_data = multi_modal_data.get(modality)
    if modality_data is None:
        return None
    media_tokens_preexpanded = multi_modal_data.get("media_tokens_preexpanded", False)
    if not isinstance(media_tokens_preexpanded, bool):
        raise TypeError(
            "multi_modal_data['media_tokens_preexpanded'] must be a bool, "
            f"got {type(media_tokens_preexpanded)}."
        )
    metadata = {"media_tokens_preexpanded": True} if media_tokens_preexpanded else {}
    expandable_token_ids = multi_modal_data.get("expandable_token_ids")
    if expandable_token_ids is not None:
        if not isinstance(expandable_token_ids, Collection) or any(
            type(token_id) is not int for token_id in expandable_token_ids
        ):
            raise TypeError(
                "multi_modal_data['expandable_token_ids'] must be a collection of ints, "
                f"got {expandable_token_ids!r}."
            )
        metadata["expandable_token_ids"] = sorted(expandable_token_ids)

    # Serialize.
    raw_items = _normalize_raw_media_items(modality_data)
    if raw_items is not None:  # list[bytes]
        media_hash_keychain = compute_media_hash_keychain(modality, raw_items)
        return {modality: raw_items, "media_hash_keychain": media_hash_keychain, **metadata}
    elif isinstance(modality_data, dict):
        if not modality_data:
            return None
        media_hash_keychain = compute_media_hash_keychain(
            # Use media characteristics to compute per-item media
            # hashes by slicing out each item in the packed Tensor.
            modality,
            split_packed_media_items(modality_data),
        )
        wire = _serialize_inference_value(modality_data)
        return {modality: wire, "media_hash_keychain": media_hash_keychain, **metadata}
    else:
        raise TypeError(
            f"multi_modal_data[{modality!r}] must be bytes, list[bytes], or a "
            f"preprocessed tensor dict; got {type(modality_data)}."
        )


def split_multimodal_data(
    serialized: Optional[Dict[str, Any]],
) -> Tuple[Optional[Dict[str, Any]], Any]:
    """Split serialized media into a bounded descriptor and its payload.

    The descriptor rides in the metadata frame, which the coordinator decodes and
    repacks for every request; the payload rides in a body frame it forwards
    untouched. Keeping them apart is what bounds that per-request cost: the
    descriptor is a 64-character key plus two small flags, while the payload is
    raw image or video bytes, or serialized preprocessed tensors.

    Args:
        serialized: The output of :func:`serialize_multimodal_data`, or None.

    Returns:
        ``(media_meta, payload)``, both None for a text-only request.
    """
    if serialized is None:
        return None, None
    modality = "video" if "video" in serialized else "image"
    if modality not in serialized:
        raise ValueError(f"Serialized multimodal data has no media payload: {sorted(serialized)}.")
    media_meta = {key: value for key, value in serialized.items() if key != modality}
    media_meta["modality"] = modality
    return media_meta, serialized[modality]


def merge_multimodal_data(
    media_meta: Optional[Dict[str, Any]], payload: Any
) -> Optional[Dict[str, Any]]:
    """Rebuild serialized media from its descriptor and payload frames.

    Inverse of :func:`split_multimodal_data`, returning the shape
    :func:`resolve_multimodal_data_for_engine` consumes.

    Args:
        media_meta: The bounded descriptor from the metadata frame, or None.
        payload: The media payload from its own body frame.

    Returns:
        The serialized multimodal dictionary, or None for a text-only request.
    """
    if media_meta is None:
        return None
    media_meta = dict(media_meta)
    modality = media_meta.pop("modality", None)
    if modality not in ("image", "video"):
        raise ValueError(f"Media metadata carries an unsupported modality: {modality!r}.")
    return {modality: payload, **media_meta}


def resolve_multimodal_data_for_engine(
    multi_modal_data: Any,
    *,
    image_preprocessing_config: Optional[ImageProcessingConfig] = None,
    video_preprocessing_config: Optional[VideoProcessingConfig] = None,
) -> Dict[str, Any]:
    """Resolve wire-format multimodal data into dynamic-engine arguments.

    Supported modalities:

    Images:
        Raw image bytes are preprocessed into model inputs. Serialized or
        in-process preprocessed image tensor dictionaries are passed through
        as dynamic-engine image arguments.
    Video:
        Raw video bytes are decoded and sampled into model inputs. Serialized
        or in-process preprocessed tensor dictionaries are passed through.
    Audio:
        Audio does not yet have any supported data preprocessing or modeling
        formats.
    """
    if multi_modal_data is None:
        return {}
    if not isinstance(multi_modal_data, dict):
        raise TypeError(f"multi_modal_data must be a dict or None, got {type(multi_modal_data)}.")

    unsupported = set(multi_modal_data) - {
        "image",
        "video",
        "media_hash_keychain",
        "media_tokens_preexpanded",
    }
    if unsupported:
        raise NotImplementedError(
            f"Unsupported multimodal modalities: {sorted(unsupported)}; "
            "supported modalities are 'image' and 'video'."
        )
    if multi_modal_data.get("image") is not None and multi_modal_data.get("video") is not None:
        raise NotImplementedError(
            "Mixing image and video inputs in one inference request is not supported."
        )
    modality = "video" if multi_modal_data.get("video") is not None else "image"
    modality_data = multi_modal_data.get(modality)
    if modality_data is None:
        return {}
    media_tokens_preexpanded = multi_modal_data.get("media_tokens_preexpanded", False)
    if not isinstance(media_tokens_preexpanded, bool):
        raise TypeError(
            "multi_modal_data['media_tokens_preexpanded'] must be a bool, "
            f"got {type(media_tokens_preexpanded)}."
        )
    metadata = {"media_tokens_preexpanded": True} if media_tokens_preexpanded else {}
    media_hash_keychain = multi_modal_data.get("media_hash_keychain")
    if media_hash_keychain is not None:
        if (
            not isinstance(media_hash_keychain, (list, tuple))
            or not media_hash_keychain
            or any(not isinstance(key, str) or not key for key in media_hash_keychain)
        ):
            raise ValueError("Internal media_hash_keychain must contain non-empty strings.")
        metadata["media_hash_keychain"] = tuple(media_hash_keychain)
    if isinstance(modality_data, list) and all(isinstance(item, bytes) for item in modality_data):
        if modality == "video":
            if video_preprocessing_config is None:
                raise RuntimeError(
                    "Raw video data require InferenceConfig.video_preprocessing_config."
                )
            device = (
                torch.device("cuda", torch.cuda.current_device())
                if torch.cuda.is_available()
                else None
            )
            return {
                **media_preprocessing.preprocess_video_bytes_list(
                    modality_data, video_preprocessing_config, device=device
                ),
                **metadata,
            }

        if image_preprocessing_config is None:
            raise RuntimeError("Raw image data require InferenceConfig.image_preprocessing_config.")
        device = (
            torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else None
        )
        return {
            **media_preprocessing.preprocess_image_bytes_list(
                modality_data, image_preprocessing_config, device=device
            ),
            **metadata,
        }

    elif isinstance(modality_data, dict):
        kwargs = _deserialize_inference_value(modality_data)
        if not isinstance(kwargs, dict):
            raise TypeError(
                f"Wire multi_modal_data[{modality!r}] must deserialize to a dictionary, "
                f"got {type(kwargs).__name__}."
            )

        if modality == "image":
            # Reject incomplete static-tiling payloads. Static tiling (imgs +
            # num_tiles, no imgs_sizes) needs num_img_embeddings_per_tile to size
            # image-token expansion. Without it, the request would silently run as
            # text-only.
            has_num_tiles = "num_tiles" in kwargs
            has_imgs_sizes = "imgs_sizes" in kwargs
            has_per_tile = kwargs.get("num_img_embeddings_per_tile", 0) > 0
            if has_num_tiles and not has_imgs_sizes and not has_per_tile:
                raise ValueError(
                    "Static-tiling image payload requires num_img_embeddings_per_tile > 0 "
                    "when num_tiles is provided without imgs_sizes."
                )
        else:
            missing = {"imgs", "imgs_sizes", "num_frames"} - set(kwargs)
            if missing:
                raise ValueError(
                    "Preprocessed video payload requires imgs, imgs_sizes, and num_frames; "
                    f"missing {sorted(missing)}."
                )
        return {**kwargs, **metadata}

    else:
        raise TypeError(
            f"Wire multi_modal_data[{modality!r}] must be list[bytes] or a "
            f"serialized tensor dict; got {type(modality_data)}."
        )


def _routing_end(end: int, start: int) -> int:
    """Clamp a routed range's end to its start.

    A decode engine's routing starts at the prompt's end, so a request it holds with no
    generated token (a zero budget, or a stop word stripped from the transferred token)
    would otherwise get the negative range `[P, P - 1)`; it routes no token.
    """
    return max(end, start)


def _merge_routing(
    parts: List[np.ndarray], total_rows: int, start_row: int = 0
) -> Optional[np.ndarray]:
    """Combine the routing of a sequence's segments.

    Each segment's routing starts at the same absolute row, `start_row`, and covers the
    rows its segment ran forward, so a later segment extends an earlier one.

    Args:
        parts: Each segment's routing, `[rows, num_layers, topk]`, starting at `start_row`.
        total_rows: End (exclusive) of the rows the merged routing must cover.
        start_row: The absolute row every part starts at.
    """
    if parts and total_rows == start_row:
        return parts[0][:0]  # An empty range, e.g. a decode import that routes no token.
    merged, covered = [], 0
    for part in parts:
        if len(part) > covered:
            merged.append(part[covered:])
            covered = len(part)
    if not merged or covered != total_rows - start_row:
        return None
    if any(part.shape[1:] != merged[0].shape[1:] for part in merged[1:]):
        return None  # ensure sure we can't record segments with different topk
    return np.concatenate(merged)


def unwrap_serialized_tensors(serialized_request: dict) -> dict:
    """Unwrap serialized tensor tuples produced by serialize() into plain lists.

    Args:
        serialized_request (dict): A dict produced by `serialize()`.

    Returns:
        dict: A shallow copy with tensor wrapper tuples replaced by plain lists.
    """
    return {
        k: (
            deserialize_tensor(v[1]).tolist()
            if isinstance(v, (list, tuple)) and len(v) == 2 and v[0] == "tensor"
            else v
        )
        for k, v in serialized_request.items()
    }


# class syntax
class Status(Enum):
    """Enum for status"""

    WAITING_IN_QUEUE = 1
    ACTIVE_AND_GENERATING_TOKENS = 2
    ACTIVE_BUT_NOT_GENERATING_TOKENS = 3
    COMPLETED = 4
    FAILED = 5


# =========================================================================
# Hash computation for prefix caching
# =========================================================================


def compute_routing_block_hashes(
    tokens: Union[torch.Tensor, Sequence[int]],
    block_size: int,
    expandable_token_ids: Optional[Collection[int]] = None,
) -> List[int]:
    """Block hashes used for prefix-affinity routing, shared by the client and coordinator.

    Runs of ``expandable_token_ids`` are collapsed to one token.
    """
    token_list = tokens.tolist() if isinstance(tokens, torch.Tensor) else list(tokens)
    if expandable_token_ids:
        # Remove engine-expandable media placeholder tokens, which appear in subsequent
        # turns differently than the initial turn when prefix-stitching and ends up
        # turn-lagging the affinity score.
        token_list = [
            token
            for i, token in enumerate(token_list)
            if i == 0 or token not in expandable_token_ids or token != token_list[i - 1]
        ]
    return compute_block_hashes_batched(torch.tensor(token_list, dtype=torch.int64), block_size)


def compute_block_hashes_batched(
    prompt_tokens: torch.Tensor, block_size: int, cache_salt: Optional[dict[int, str]] = None
) -> List[int]:
    """Compute SHA-256 based hashes for all complete blocks in a prompt.

    Each block hash is computed as SHA-256(parent_digest || block_bytes), where
    parent_digest chains from the previous block (starting from an empty bytestring).
    This provides cryptographic collision resistance with no exploitable algebraic
    structure.

    Args:
        prompt_tokens: All prompt token IDs, shape [seq_len].
        block_size: Number of tokens per block.
        cache_salt: Optional request-input identity mixed into every chained
            block hash at token positions specified by integer keys in the dict.

    Returns:
        List of positive integer hash values in [1, 2^63-1], one per complete block.
    """
    num_complete_blocks = len(prompt_tokens) // block_size
    if num_complete_blocks == 0:
        return []

    # Single GPU->CPU transfer, get contiguous bytes
    tokens_cpu = prompt_tokens[: num_complete_blocks * block_size].to(torch.int64).cpu()
    tokens_bytes = tokens_cpu.numpy().tobytes()
    block_byte_size = block_size * tokens_cpu.element_size()  # 8 bytes per int64

    # Compute block salts.
    block_salt = {}
    if cache_salt:
        for token_idx, salt_str in sorted(cache_salt.items(), key=lambda x: x[0]):
            # Convert token positions to block positions.
            block_salt_idx = token_idx // block_size
            block_salt.setdefault(block_salt_idx, []).append((token_idx, salt_str))

    hashes = []
    parent_digest = b""
    for i in range(num_complete_blocks):
        # Get block token bytes.
        block_bytes = tokens_bytes[i * block_byte_size : (i + 1) * block_byte_size]
        # Construct a prefix block hash digest.
        if i in block_salt:
            # Merge salts that land in the same block.
            hash_obj = hashlib.sha256(parent_digest)
            hash_obj.update(b"inference-block-salt")
            for token_idx, salt in block_salt[i]:
                hash_obj.update(token_idx.to_bytes(8, "big"))
                _update_hash_payload(hash_obj, b"S", salt.encode())
            # Compute salted token block digest.
            hash_obj.update(block_bytes)
            digest = hash_obj.digest()
        else:
            # Token block hash only. No salt.
            digest = hashlib.sha256(parent_digest + block_bytes).digest()

        # Map to positive int64 range [1, 2^63-1], avoiding sentinels -1 and 0
        raw = int.from_bytes(digest[:8], byteorder='little', signed=False)
        hash_val = (raw % (2**63 - 1)) + 1

        hashes.append(hash_val)
        parent_digest = digest  # Full 32-byte digest chains into next block

    return hashes


@dataclass(kw_only=True)
class InferenceRequest:
    """Class for one inference request

    Containing relevant data for an inference request

    """

    request_id: int
    prompt: str
    sampling_params: Optional[SamplingParams] = None
    inference_parameters: Optional[SamplingParams] = None
    prompt_tokens: Optional[List[int]] = None
    # Prompt token count. Always populated when serializing a finished request so the
    # API can report usage.prompt_tokens even when the prompt_tokens tensor itself is
    # dropped from the payload (see SamplingParams.return_prompt_tokens).
    prompt_length: Optional[int] = None
    arrival_time: Optional[float] = None
    status: Optional[Status] = None
    encoder_prompt: Optional[str] = None
    generated_text: Optional[str] = None
    segments: Optional[List[str]] = None
    generated_segments: Optional[List[str]] = None
    generated_sequence_lengths: Optional[List[int]] = None
    generated_tokens: Optional[torch.Tensor] = None
    prompt_log_probs: Optional[torch.Tensor] = None
    generated_log_probs: Optional[torch.Tensor] = None
    prompt_top_n_logprobs: Optional[List[Dict[str, float]]] = None
    generated_top_n_logprobs: Optional[List[Dict[str, float]]] = None
    generated_length: Optional[int] = None
    # Set by the engine at termination, preserved across serialization/merging.
    finish_reason: Optional[str] = None
    tpot: List[float] = field(default_factory=list)

    def __post_init__(self):
        if self.sampling_params is None and self.inference_parameters is not None:
            warnings.warn(
                "`inference_parameters` renamed to `sampling_params`, and the "
                "previous name will be removed in Mcore 0.14."
            )
            self.sampling_params = self.inference_parameters

    def serialize(self) -> dict:
        """Converts the instance into a serializable dictionary.

        Returns:
            (dict) A dictionary representation of the instance suitable for
                serialization.
        """
        # Dataclass to dict.
        # do not use asdict(self) - it has very high CPU overheads
        # and if there are tensors, it will try to deepcopy them
        obj = self.__dict__.copy()  # shallow dict copy
        obj["status"] = self.status.name if self.status else None
        obj["sampling_params"] = self.sampling_params.serialize() if self.sampling_params else None
        obj["inference_parameters"] = (
            self.inference_parameters.serialize() if self.inference_parameters else None
        )

        # Serialize tensors and numpy arrays.
        obj = {
            k: (
                ("tensor", serialize_tensor(v))
                if isinstance(v, torch.Tensor)
                else ("ndarray", serialize_ndarray(v)) if isinstance(v, np.ndarray) else v
            )
            for k, v in obj.items()
        }
        return obj

    @classmethod
    def deserialize(cls, obj: dict) -> "InferenceRequest":
        """Deserialize request.

        Args:
            obj (dict): Serialized request data.

        Returns:
            (InferenceRequest) Deserialized request.
        """

        # Initialize request.
        request = cls(**obj)
        request._post_deserialize(obj)
        return request

    def _post_deserialize(self, obj: dict):
        """
        This is called after the dataclass is initialized to handle any special
        deserialization logic.
        """
        # Deserialize status.
        self.status = None if obj["status"] is None else Status[obj["status"]]
        self.sampling_params = (
            None
            if obj["sampling_params"] is None
            else SamplingParams.deserialize(obj["sampling_params"])
        )
        self.inference_parameters = (
            None
            if obj["inference_parameters"] is None
            else SamplingParams.deserialize(obj["inference_parameters"])
        )

        # Deserialize tensors, numpy arrays, and sampling params.
        for k, v in obj.items():
            if isinstance(v, list) and len(v) == 2 and v[0] == "tensor":
                setattr(self, k, deserialize_tensor(v[1]))
            elif isinstance(v, list) and len(v) == 2 and v[0] == "ndarray":
                setattr(self, k, deserialize_ndarray(v[1]))


class DynamicInferenceEventType(Enum):
    """Dynamic inference event type."""

    ADD_ENGINE = auto()  # When request is added to engine via _add_request()
    ADD_CONTEXT = auto()  # When request is added to context (scheduled for prefill)
    GENERATED_TOKEN = auto()  # When an output token is generated (payload = {"token_id": int})
    PAUSE = auto()
    EVICT = auto()
    FINISH = auto()
    FAIL = auto()
    ERROR_TRANSIENT = auto()
    ERROR_NONTRANSIENT = auto()


@dataclass(kw_only=True)
class DynamicInferenceEvent:
    """A lifecycle event for a dynamic inference requests.

    An event is currently one of the following:

    - request added
    - request paused
    - request evicted
    - request finished
    - request failed
    - request error (transient)
    - request error (non-transient, i.e. fatal)
    """

    timestamp: Optional[float] = None
    type: DynamicInferenceEventType
    payload: Optional[Any] = None

    def __post_init__(self):

        # Timestamp.
        if self.timestamp is None:
            self.timestamp = time.time()

        # Validate type.
        assert isinstance(self.type, DynamicInferenceEventType)

        # Validate payload.
        if self.type in (
            DynamicInferenceEventType.ERROR_TRANSIENT,
            DynamicInferenceEventType.ERROR_NONTRANSIENT,
        ):
            assert self.payload is not None
        elif self.type == DynamicInferenceEventType.GENERATED_TOKEN:
            assert (
                self.payload is not None
                and isinstance(self.payload, dict)
                and "token_id" in self.payload
            )
        else:
            assert self.payload is None

    def __str__(self):
        if self.type == DynamicInferenceEventType.GENERATED_TOKEN:
            payload_str = f", token={self.payload['token_id']}"
        elif self.payload is None:
            payload_str = ""
        else:
            payload_str = f", {type(self.payload).__name__}"
        return f"[{self.timestamp:.3f}] {self.type.name}{payload_str}"

    def serialize(self) -> dict:
        """Converts the instance into a serializable dictionary.

        Returns:
            dict: Full event dict.
        """
        nvtx_range_push("DynamicInferenceEvent.serialize")
        # do not use asdict(self) - it has very high CPU overheads
        # and if there are tensors, it will try to deepcopy them
        obj = self.__dict__.copy()
        obj["type"] = self.type.name

        # Serialize payload.
        if self.payload is not None:
            if self.type in (
                DynamicInferenceEventType.ERROR_TRANSIENT,
                DynamicInferenceEventType.ERROR_NONTRANSIENT,
            ):
                from .contexts.dynamic_context import ContextErrorFactory  # avoid circular import.

                obj["payload"] = ContextErrorFactory.serialize(self.payload)

        nvtx_range_pop("DynamicInferenceEvent.serialize")
        return obj

    @classmethod
    def deserialize(cls, obj: dict) -> "DynamicInferenceEvent":
        """Deserialize event.

        Args:
            obj: Serialized event data dict.

        Returns:
            (DynamicInferenceEvent) Deserialized event.
        """
        event_type = DynamicInferenceEventType[obj["type"]]

        # Pre-process payload before construction (since __post_init__ validates types).
        init_obj = {**obj, "type": event_type}
        if obj["payload"] is not None:
            if event_type in (
                DynamicInferenceEventType.ERROR_TRANSIENT,
                DynamicInferenceEventType.ERROR_NONTRANSIENT,
            ):
                from .contexts.dynamic_context import ContextErrorFactory  # avoid circular import.

                init_obj["payload"] = ContextErrorFactory.deserialize(obj["payload"])

        return cls(**init_obj)


# The sampling metadata of a greedy request: the neutral values of a padding row.
_GREEDY_SAMPLING_METADATA = {"temperature": 1.0, "top_k": 0, "top_p": 0.0}


@experimental_api
@dataclass(kw_only=True)
class DynamicInferenceRequest(InferenceRequest):
    """Class for one inference request

    Containing relevant data for an dynamic inference request

    """

    request_id: int
    # `request_id` is per-engine, do not cross DP, and do not persist.
    # A uuid is globally unique and can be used to track down individual requests.
    uid: str = field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex}")
    prompt: Optional[str] = None
    prompt_tokens: Optional[torch.Tensor] = None
    # Media tensors the vision encoder consumed; kept for the payload stager, never on the wire.
    media_tensors: Optional[Dict[str, torch.Tensor]] = None
    # Opaque JSON/msgpack-compatible metadata owned by an external payload stager.
    offload_params: Optional[Dict[str, Any]] = None
    # remaining prompt tokens are used for chunked prefill
    remaining_prompt_tokens: Optional[torch.Tensor] = None
    policy_epoch: Optional[list[tuple[int, int]]] = None
    kv_cache_epoch: Optional[list[tuple[int, int]]] = None
    latency: Optional[float] = None
    # routing_indices is reconstructed from per-block storage when a request finishes.
    routing_indices: Optional[np.ndarray] = None
    # Absolute token position of routing_indices' first row. Zero unless this engine ran
    # only part of the sequence forward: a disaggregated decode engine imports the prompt's
    # KV without its routing, so it reports routing from the prompt's end.
    routing_token_offset: int = 0
    finished_chunk_token_count: int = 0
    stop_word_ids: Optional[List[List[int]]] = None  # Tokenized stop words (populated internally)
    # Consecutive steps this request has been deferred by CG-aware admission gating.
    # Reset to 0 on successful admission. Used only for starvation logging.
    cg_wait_iters: int = 0

    # Prefix caching fields
    block_size_tokens: Optional[int] = None  # Block size for hash computation
    enable_prefix_caching: bool = False  # Whether prefix caching is enabled
    # Prompt tokens whose prefill was skipped via prefix caching; accumulated across chunks.
    num_cached_tokens: int = 0
    # Cached prompt log-probs for skipped tokens, waiting to be placed in order as
    # (first source position, selected, top-N values, top-N token IDs). Engine-only.
    cached_prompt_log_probs: List[Tuple[int, np.ndarray, np.ndarray, np.ndarray]] = field(
        default_factory=list, repr=False
    )
    # Length of the leading run of this request's blocks that was obtained by hash
    # match rather than computed. Accumulated across prefill chunks by the context,
    # which uses it to avoid rewriting KV into blocks that already hold it.
    num_matched_prefix_blocks: int = 0
    # First block kept private after MTP declines a cached prefix block. Neither it nor
    # its descendants may be registered or inherited by a later chunk: the request does
    # not own the canonical ancestor. Persists across prefill chunks.
    mtp_private_suffix_start: Optional[int] = None
    # Mapping from token position to media hash for salting block hashes when caching
    # KV and SSM values. By aligning each media item to the first prefix block in which
    # their media embeddings appear, we can accurately retrieve prefix blocks that are
    # not affected by subsequent changes in media embeddings.
    block_hash_salt: Optional[Dict[int, str]] = None

    # Computed field - not passed by caller
    precomputed_block_hashes: List[int] = field(default_factory=list)

    # KV handoff metadata describing this request's pinned prefill state.
    # Used by decode-side pulls and prefill-side pushes.
    # Shape: {"request_id", "block_ids", "kv_meta"}.
    # Hybrid models may add kv_meta["ssm"] for recurrent state.
    disaggregated_params: Optional[dict] = None

    # Wire-only keys. Nothing reads or sets these instance attributes: serialize() writes
    # the wire keys from its own arguments (payload_offloaded=True after dropping the
    # per-token payload and prompt tensors the RequestPayloadStager took custody of;
    # payload_stage_metadata from the stager's response metadata) and the REST endpoints
    # read them off the wire dict. The fields exist only so deserialize()'s cls(**obj)
    # accepts a reply that carries them.
    payload_offloaded: bool = False
    payload_stage_metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.sampling_params = copy.deepcopy(self.sampling_params)
        if self.prompt_tokens is not None:
            self.remaining_prompt_tokens = self.prompt_tokens

        # Compute block hashes for prefix matching (skip if already provided, e.g. from `merge`).
        if (
            self.enable_prefix_caching
            and self.block_size_tokens is not None
            and self.prompt_tokens is not None
            and not self.precomputed_block_hashes
        ):
            self._compute_block_hashes()

    def _compute_block_hashes(self) -> None:
        """Compute hashes for all complete blocks in the prompt.

        After this call:
        - precomputed_block_hashes is [] if prompt < block_size (no complete blocks)
        - precomputed_block_hashes is [hash1, ...] for N complete blocks
        """
        self.precomputed_block_hashes = compute_block_hashes_batched(
            self.prompt_tokens, self.block_size_tokens, cache_salt=self.block_hash_salt
        )

    def resalt_block_hashes(self, block_hash_salt: Optional[Dict[int, str]]) -> None:
        """Replace the block-hash salt and recompute the prompt's block hashes.

        Only valid for a request that holds no KV yet (nothing prefilled, matched,
        or generated), since its hash chain must not change under blocks it
        already owns. Clears any recorded prefix-match state.
        """
        self.block_hash_salt = block_hash_salt
        self.num_matched_prefix_blocks = 0
        self.mtp_private_suffix_start = None
        if (
            self.enable_prefix_caching
            and self.block_size_tokens is not None
            and self.prompt_tokens is not None
        ):
            self._compute_block_hashes()

    @property
    def remaining_prompt_length(self):
        """
        Get the length of the remaining prompt tokens.
        """
        return len(self.remaining_prompt_tokens)

    ttft: Optional[float] = None
    events: List[DynamicInferenceEvent] = field(default_factory=list)
    event_add_engine: Optional[DynamicInferenceEvent] = field(default=None, repr=False)
    generated_tokens: List[int] = field(default_factory=list)
    # Speculative decoding (e.g. MTP): tokens emitted for this request on each engine step --
    # accepted drafts + 1 for a decode step, 1 for the prefill step. Sums to `generated_length`,
    # so a client can reconstruct per-step acceptance lengths. Empty when spec decoding is off.
    acceptance_step_lengths: List[int] = field(default_factory=list)

    def finalize_text(self, tokenizer: Any) -> "DynamicInferenceRequest":
        """Populate generated text by decoding the complete generated token stream.

        Args:
            tokenizer: Tokenizer used to decode ``generated_tokens``.

        Returns:
            This request, with ``generated_text`` populated.

        Raises:
            ValueError: If ``tokenizer`` is ``None``.
        """
        if tokenizer is None:
            raise ValueError("tokenizer must not be None")
        if self.generated_text is not None:
            return self

        detokenize_stop_sequence = getattr(self.sampling_params, "detokenize_stop_sequence", False)
        self.generated_text = detokenize_tokens(
            tokenizer, self.generated_tokens, remove_EOD=not detokenize_stop_sequence
        )
        return self

    def __str__(self):
        return ", ".join(
            (
                f"id {self.request_id}",
                f"{self.status.name}" if self.status is not None else "[NOT ADDED]",
                f"prompt len {len(self.prompt_tokens)}",
                f"gen len {len(self.generated_tokens)}",
                f"num events {len(self.events)}",
            )
        )

    def serialize(
        self,
        payload_offloaded: bool = False,
        payload_stage_metadata: Optional[Dict[str, Any]] = None,
    ):
        """Converts the instance into a serializable dictionary.

        Args:
            payload_offloaded (bool): Drop the per-token payload (log probs, MoE routing
                indices) from the wire; the engine's RequestPayloadStager has custody of it.
            payload_stage_metadata: Opaque metadata returned by the stager for the
                REST endpoint to attach to its response.

        Returns:
            (dict) A dictionary representation of the instance suitable for
                serialization.
        """
        nvtx_range_push("DynamicInferenceRequest.serialize")

        # The prompt length is always reported (needed for usage.prompt_tokens),
        # but the prompt tensor views are dropped from the wire payload unless the
        # client asked for them back (return_prompt_tokens). Null all prompt tensor
        # views around super(), then restore the request's local state.
        prompt_len = len(self.prompt_tokens) if self.prompt_tokens is not None else None

        # Sanity check routing_indices: ndarray [end - start, num_layers, topk]
        if self.routing_indices is not None:
            start, end = self.routing_token_range()
            assert self.routing_indices.shape[0] == end - start, (
                f"routing_indices first dimension {self.routing_indices.shape[0]} does not match "
                f"routed tokens [{start}, {end})."
            )

        # An offloaded reply never carries the prompt tensors: the stager already holds
        # the prompt ids in OffloadedRequestPayload.prompt_tokens, and for long
        # conversations they dominate the reply size that offload exists to remove.
        # Otherwise they are opt-in via SamplingParams.return_prompt_tokens (and dropped
        # when sampling_params is None).
        should_drop_prompt_tokens = payload_offloaded or not getattr(
            self.sampling_params, "return_prompt_tokens", False
        )
        dropped_fields = {}
        if should_drop_prompt_tokens:
            for field_name in ("prompt_tokens", "remaining_prompt_tokens"):
                if getattr(self, field_name) is not None:
                    dropped_fields[field_name] = getattr(self, field_name)
        if payload_offloaded:
            dropped_fields["generated_log_probs"] = self.generated_log_probs
            dropped_fields["prompt_log_probs"] = self.prompt_log_probs
            dropped_fields["routing_indices"] = self.routing_indices

        # Dropped fields are nulled only for the duration of super().serialize();
        # this mutate-and-restore makes serialize() non-reentrant on one request object.
        try:
            for field_name in dropped_fields:
                setattr(self, field_name, None)
            obj = super().serialize()
        finally:
            for field_name, value in dropped_fields.items():
                setattr(self, field_name, value)
            nvtx_range_pop("DynamicInferenceRequest.serialize")

        obj["events"] = [e.serialize() for e in self.events]
        obj.pop("event_add_engine", None)
        obj.pop("cached_prompt_log_probs", None)
        # Request metadata is input-only. Only the stager's response metadata
        # crosses back to the REST endpoint.
        obj.pop("offload_params", None)
        obj.pop("media_tensors", None)
        # Engine-only prefix-cache salt maps use integer token positions as keys.
        # Remove them because reply decoding requires string/bytes MessagePack map keys.
        obj.pop("block_hash_salt", None)
        obj.pop("media_block_hash_index", None)
        obj.pop("media_hash_keychain", None)
        obj["prompt_length"] = prompt_len
        obj["payload_offloaded"] = payload_offloaded
        obj["payload_stage_metadata"] = dict(payload_stage_metadata or {})

        return obj

    def _post_deserialize(self, obj):
        super()._post_deserialize(obj)
        self.events = [DynamicInferenceEvent.deserialize(e) for e in obj.get("events", [])]

    def routing_token_range(self) -> Tuple[int, int]:
        """The absolute token positions `[start, end)` a finished request's routing covers.

        A token has routing once it runs forward. The last generated token never does, so a
        request routes `prompt + generated - 1` tokens. A prefill handoff ends at the prompt:
        it runs every prompt token forward and hands its sampled token to the decode engine,
        which runs it. Routing starts at `routing_token_offset`.
        """
        prompt_len = len(self.prompt_tokens)
        if self.sampling_params is not None and self.sampling_params.do_kv_handoff:
            end = prompt_len
        else:
            end = prompt_len + len(self.generated_tokens) - 1
        return self.routing_token_offset, _routing_end(end, self.routing_token_offset)

    @property
    def tracked_metadata(self) -> List[Any]:
        """Obtain an ordered list of all request metadata to be tracked by the context.

        This consists of metadata that is used to inform text generation.
        The values of such fields are tensorized and kept aligned with the current active batch.

        Note that while the general request object is mutable, this metadata is
        inherently assumed to remain immutable once the request becomes active.
        """
        sp = self.sampling_params
        if sp.termination_id is None:
            if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                warnings.warn(
                    f"DynamicInferenceRequest {self.request_id} has no termination_id set "
                    "in its sampling_params. Defaulting to -1."
                )
            sp.termination_id = -1
        # A greedy request takes its argmax, so its sampling columns are neutral, as for a
        # padding row: its filters never select another request's kernel, and no zero
        # temperature reaches a division.
        neutral = _GREEDY_SAMPLING_METADATA if sp.is_greedy else {}
        return [
            (-1 if field == "seed" and sp.seed is None else neutral.get(field, getattr(sp, field)))
            for field, _ in self.get_metadata_types()
        ]

    @staticmethod
    def get_metadata_types() -> List[Tuple[str, torch.dtype]]:
        """Keeps track of all request metadata names and dtypes.

        Returns:
            List[Tuple[str, torch.dtype]]: Mapping from metadata name to:
                name (str) - The name of the metadata field.
                dtype (torch.dtype) - The datatype of the metadata.
        """
        return [
            ("temperature", torch.float32),
            ("top_k", torch.int32),
            ("top_p", torch.float32),
            ("termination_id", torch.int64),
            ("return_log_probs", torch.bool),
            ("skip_prompt_log_probs", torch.bool),
            ("top_n_logprobs", torch.int32),
            ("seed", torch.int64),
            ("is_greedy", torch.bool),
        ]

    def add_event(
        self, type: DynamicInferenceEventType, payload: Optional[Any] = None
    ) -> DynamicInferenceEvent:
        """Add event."""
        event = DynamicInferenceEvent(type=type, payload=payload)
        self.events.append(event)
        return event

    def add_event_add_engine(self):
        """Add 'add_engine' event - called when request enters the engine queue."""
        self.event_add_engine = self.add_event(DynamicInferenceEventType.ADD_ENGINE)
        return self.event_add_engine

    def add_event_add_context(self):
        """Add 'add_context' event - called when request is added to context for prefill."""
        return self.add_event(DynamicInferenceEventType.ADD_CONTEXT)

    def add_event_generated_token(
        self,
        token: int,
        blocks_total: Optional[int] = None,
        blocks_hashed_total: Optional[int] = None,
        blocks_hashed_active: Optional[int] = None,
        blocks_ref_count: Optional[int] = None,
        pre_fwd_active_token_count: Optional[int] = None,
        pre_fwd_step_count: Optional[int] = None,
    ):
        """Add 'generated_token' event - records each generated token.

        Args:
            token (int): The token ID that was generated.
            blocks_total (int): Total block capacity from allocator.
            blocks_hashed_total (int): All allocated (hashed) blocks.
            blocks_hashed_active (int): Blocks with ref_count > 0.
            blocks_ref_count (int): Sum of block ref counts from allocator.
            pre_fwd_active_token_count (int): Active token count before forward pass.
            pre_fwd_step_count (int): Step count before forward pass.
        """
        payload = {"token_id": token}
        if blocks_total is not None:
            payload["blocks_total"] = blocks_total
        if blocks_hashed_total is not None:
            payload["blocks_hashed_total"] = blocks_hashed_total
        if blocks_hashed_active is not None:
            payload["blocks_hashed_active"] = blocks_hashed_active
        if blocks_ref_count is not None:
            payload["blocks_ref_count"] = blocks_ref_count
        if pre_fwd_active_token_count is not None:
            payload["pre_fwd_active_token_count"] = pre_fwd_active_token_count
        if pre_fwd_step_count is not None:
            payload["pre_fwd_step_count"] = pre_fwd_step_count
        return self.add_event(DynamicInferenceEventType.GENERATED_TOKEN, payload)

    def add_event_pause(self):
        """Add 'pause' event."""
        return self.add_event(DynamicInferenceEventType.PAUSE)

    def add_event_evict(self):
        """Add 'evict' event."""
        return self.add_event(DynamicInferenceEventType.EVICT)

    def add_event_finish(self):
        """Add 'finish' event."""
        return self.add_event(DynamicInferenceEventType.FINISH)

    def add_event_fail(self):
        """Add 'fail' event."""
        return self.add_event(DynamicInferenceEventType.FAIL)

    def add_event_error_transient(self, error: Exception):
        """Add transient error event."""
        return self.add_event(DynamicInferenceEventType.ERROR_TRANSIENT, error)

    def add_event_error_nontransient(self, error: Exception):
        """Add non-transient error event."""
        return self.add_event(DynamicInferenceEventType.ERROR_NONTRANSIENT, error)

    def succeeded(self) -> bool:
        """Request experienced no non-transient errors."""
        return self.status == Status.COMPLETED

    def failed(self) -> bool:
        """Request experienced non-transient error."""
        return self.status == Status.FAILED


@dataclass(kw_only=True)
class DynamicInferenceRequestRecord:
    """Internal engine history across request checkpoints."""

    requests: list[DynamicInferenceRequest] = field(default_factory=list)
    latency: Optional[float] = None

    @classmethod
    def from_request(cls, request: DynamicInferenceRequest) -> "DynamicInferenceRequestRecord":
        """Initialize record from a single request.

        Args:
            request (DynamicInferenceRequest): Initial request.

        Returns:
            (DynamicInferenceRequestRecord) A record.
        """
        record = cls()
        record.requests.append(request)
        return record

    @classmethod
    def from_resumed_generation(
        cls,
        first: DynamicInferenceRequest,
        resumed: "ResumedGeneration",
        *,
        generation_epoch: Optional[int],
    ) -> "DynamicInferenceRequestRecord":
        """Build the record the engine admits for a request that resumes a generation.

        Args:
            first: The request built from the new submission, on the prompt as this engine
                expanded it. It becomes the record's first segment and takes over the resumed
                generation's tokens, scores, stamps, evictions and budget.
            resumed: The generation the prompt preparer handed back, decoded from its wire form:
                what an earlier engine generated for this request and whether it ended.
            generation_epoch: This engine's current epoch, stamped on the continuation when it
                differs from the resumed generation's last.

        Returns:
            A completed one-segment record when the generation already ended; otherwise two
            segments, the resumed prefix evicted and the continuation the engine schedules.

        Raises:
            ValueError: When the resumed generation does not fit the request it resumes.
        """
        if resumed.log_probs is None and first.sampling_params.return_log_probs:
            raise ValueError(
                "resumed generation carries no log probs for a request that returns them"
            )
        if resumed.generated_top_n_logprobs is None and first.sampling_params.top_n_logprobs > 0:
            raise ValueError(
                "resumed generation carries no top-N log probs for a request that returns them"
            )
        if resumed.policy_epoch is None and generation_epoch is not None:
            raise ValueError(
                "resumed generation carries no policy epoch for an engine that stamps one"
            )
        prompt_length = len(first.prompt_tokens)  # expanded: the prompt the stamps were made on
        tokens = resumed.token_ids
        for name, boundaries in (
            ("policy_epoch", resumed.policy_epoch),
            ("kv_cache_epoch", resumed.kv_cache_epoch),
        ):
            # A stamp sits on an existing token:
            # at the earliest, the prompt's last, before any generation;
            # at the latest, the last generated token.
            if boundaries is not None and any(
                not prompt_length - 1 <= position <= prompt_length + len(tokens) - 1
                for position, _ in boundaries[1:]
            ):
                raise ValueError(
                    f"resumed generation has {name} boundaries outside the sequence it resumes"
                )
        routing, total_tokens = resumed.routing_indices, prompt_length + len(tokens)
        routing_offset = resumed.routing_token_offset
        if routing_offset > prompt_length:
            raise ValueError(
                f"resumed generation has routing from token {routing_offset}, past its prompt "
                f"of {prompt_length}"
            )
        # The last token never ran forward: a sequence of T tokens routes T - 1 of them,
        # from the routing offset (a disaggregated decode engine routes from the prompt's end).
        routed = _routing_end(total_tokens - 1, routing_offset) - routing_offset
        if routing is not None and routing.shape[0] != routed:
            raise ValueError(
                f"resumed generation has routing indices for {routing.shape[0]} tokens of a "
                f"sequence of {total_tokens} routed from token {routing_offset}"
            )
        first.sampling_params.num_tokens_to_generate = resumed.num_tokens_to_generate
        first.sampling_params.num_tokens_total = None
        first.generated_tokens = tokens
        first.generated_length = len(tokens)
        first.generated_log_probs = resumed.log_probs
        first.prompt_log_probs = resumed.prompt_log_probs
        first.generated_top_n_logprobs = resumed.generated_top_n_logprobs
        first.prompt_top_n_logprobs = resumed.prompt_top_n_logprobs
        first.acceptance_step_lengths = list(resumed.acceptance_step_lengths)
        first.finish_reason = resumed.finish_reason
        first.routing_indices = routing
        first.routing_token_offset = routing_offset
        first.policy_epoch = None if resumed.policy_epoch is None else list(resumed.policy_epoch)
        first.kv_cache_epoch = (
            None if resumed.kv_cache_epoch is None else list(resumed.kv_cache_epoch)
        )
        for _ in range(resumed.num_evictions):
            first.add_event_evict()
        record = cls.from_request(first)
        if resumed.finish_reason is not None:  # ended on its first engine: served as it stands
            first.status = Status.COMPLETED
            return record
        first.add_event_evict()
        record.checkpoint()
        continuation = record[-1]
        if generation_epoch is not None and continuation.policy_epoch[-1][1] != generation_epoch:
            continuation.policy_epoch.append((prompt_length + len(tokens) - 1, generation_epoch))
        return record

    def __getitem__(self, idx: int) -> DynamicInferenceRequest:
        """Get request by index.

        Args:
            idx (int): Request index.

        Returns:
            (DynamicInferenceRequest) Request object.
        """
        return self.requests[idx]

    @property
    def request_id(self) -> int:
        """Get request id.

        Returns:
            (int) Request id.
        """
        return self.requests[0].request_id

    def checkpoint(self) -> None:
        """Maintain reference to previous request, and then append a new request
        that concatenates the previous prompt and generations."""

        old_request = self[-1]

        # Engine-created epoch entries are immutable (token index, epoch) tuples, and
        # the engine only appends to the outer list, so list.copy() provides isolation
        # without the recursive cost of deepcopy. MessagePack can deserialize tuples
        # as mutable lists, which would require a deep copy if entries were mutated in
        # place, but current engine paths never perform such mutations.
        policy_epoch = (
            old_request.policy_epoch.copy() if old_request.policy_epoch is not None else None
        )

        # Reset kv_cache_epoch to None: the KV cache is recomputed fresh after checkpoint;
        # the engine's stamping logic will initialize a new stamp record with the recompute epoch.
        kv_cache_epoch = None

        # New prompt (concatenate prompt + generated tokens).
        new_prompt_tokens = torch.cat(
            (
                old_request.prompt_tokens,
                torch.tensor(
                    old_request.generated_tokens,
                    dtype=old_request.prompt_tokens.dtype,
                    device=old_request.prompt_tokens.device,
                ),
            ),
            dim=0,
        )

        # Preserve prefix-cache configuration and let __post_init__ recompute hashes for the
        # expanded prompt. The previous hash list may not include newly completed blocks.
        # DynamicInferenceRequest.__post_init__ deep-copies sampling_params, including
        # dynamically added fields, so the new request owns the copy adjusted below.
        common_kwargs = dict(
            request_id=old_request.request_id,
            uid=old_request.uid,
            prompt_tokens=new_prompt_tokens,
            media_tensors=old_request.media_tensors,
            sampling_params=old_request.sampling_params,
            offload_params=old_request.offload_params,
            status=old_request.status,
            finish_reason=old_request.finish_reason,
            policy_epoch=policy_epoch,
            kv_cache_epoch=kv_cache_epoch,
            routing_token_offset=old_request.routing_token_offset,
            stop_word_ids=copy.deepcopy(old_request.stop_word_ids),
            block_size_tokens=old_request.block_size_tokens,
            enable_prefix_caching=old_request.enable_prefix_caching,
            block_hash_salt=old_request.block_hash_salt,
        )
        # Preserve the VLM subtype and multimodal fields so a suspend/resume
        # cycle doesn't downcast the request to text-only and lose its imgs /
        # embeddings / token mask.
        if isinstance(old_request, DynamicVLMInferenceRequest):
            new_request = DynamicVLMInferenceRequest(
                **common_kwargs,
                num_img_embeddings_per_tile=old_request.num_img_embeddings_per_tile,
                imgs=old_request.imgs,
                num_tiles=old_request.num_tiles,
                imgs_sizes=old_request.imgs_sizes,
                num_frames=old_request.num_frames,
                video_frame_indices=old_request.video_frame_indices,
                video_fps=old_request.video_fps,
                media_tokens_preexpanded=old_request.media_tokens_preexpanded,
                media_block_hash_index=old_request.media_block_hash_index,
                media_hash_keychain=old_request.media_hash_keychain,
                decoder_seq_length=old_request.decoder_seq_length,
                image_embeddings=old_request.image_embeddings,
                image_token_mask=old_request.image_token_mask,
                deferred_image_embedding_count=old_request.deferred_image_embedding_count,
            )
        else:
            new_request = DynamicInferenceRequest(**common_kwargs)
        if old_request.sampling_params.num_tokens_to_generate is not None:
            new_request.sampling_params.num_tokens_to_generate = (
                old_request.sampling_params.num_tokens_to_generate
                - len(old_request.generated_tokens)
            )
        # num_tokens_total is converted to a generation budget on first
        # admission and must not be applied again to the expanded prompt.
        new_request.sampling_params.num_tokens_total = None
        # Preserve event_add_engine from old request if it exists, otherwise set it.
        # This ensures TTFT calculation works correctly for evicted/resumed requests.
        if old_request.event_add_engine is not None:
            new_request.event_add_engine = old_request.event_add_engine
        else:
            new_request.add_event_add_engine()

        # The first segment supplies the original prompt to merge(), and the
        # newest segment must remain on the active device for re-admission. A
        # superseded intermediate segment only serves as history, so keeping
        # its cumulative prompt on CUDA causes repeated checkpoints to retain
        # overlapping, steadily growing GPU allocations.
        if len(self.requests) > 1:
            old_prompt_tokens = old_request.prompt_tokens
            old_request.prompt_tokens = old_prompt_tokens.cpu()
            if old_request.remaining_prompt_tokens is old_prompt_tokens:
                old_request.remaining_prompt_tokens = old_request.prompt_tokens
            elif old_request.remaining_prompt_tokens is not None:
                old_request.remaining_prompt_tokens = old_request.remaining_prompt_tokens.cpu()
        self.requests.append(new_request)

    def merge(self) -> DynamicInferenceRequest:
        """Merge requests into a single checkpoint-agnostic request object.

        Returns:
            (DynamicInferenceRequest) Merged request.
        """

        def merge_lists(key):
            values = [getattr(request, key) for request in self.requests]
            if all(value is None for value in values):
                return None
            return [item for value in values if value is not None for item in value]

        first_request = self.requests[0]
        prompt_tokens = first_request.prompt_tokens
        prompt_text = self.requests[0].prompt
        generated_tokens = merge_lists("generated_tokens")
        # A resumed request (checkpointing) grabs routing indices from its history.
        # A recomputed request recomputes routing indices.
        # Every segment's routing starts at the first segment's offset (see checkpoint()).
        routing_indices = None
        routing_token_offset = first_request.routing_token_offset
        routing_parts = [r.routing_indices for r in self.requests if r.routing_indices is not None]
        if routing_parts:
            routing_end = len(prompt_tokens) + len(generated_tokens) - 1
            if getattr(first_request.sampling_params, "do_kv_handoff", False):
                routing_end = len(prompt_tokens)  # See routing_token_range().
            routing_end = _routing_end(routing_end, routing_token_offset)
            routing_indices = _merge_routing(routing_parts, routing_end, routing_token_offset)

        # Detach the merged result's outer epoch lists under the engine's append-only
        # mutation pattern described in checkpoint().
        latest_request = self.requests[-1]
        policy_epoch = (
            latest_request.policy_epoch.copy() if latest_request.policy_epoch is not None else None
        )
        kv_cache_epoch = (
            latest_request.kv_cache_epoch.copy()
            if latest_request.kv_cache_epoch is not None
            else None
        )
        ttft = next((request.ttft for request in self.requests if request.ttft is not None), None)
        # Preserve KV handoff metadata when merging request segments.
        disaggregated_params = self.requests[-1].disaggregated_params

        # Merged request.
        request = DynamicInferenceRequest(
            request_id=self.requests[0].request_id,
            uid=self.requests[0].uid,
            prompt=prompt_text,
            prompt_tokens=prompt_tokens,
            media_tensors=first_request.media_tensors,
            offload_params=first_request.offload_params,
            prompt_log_probs=self.requests[0].prompt_log_probs,
            prompt_top_n_logprobs=self.requests[0].prompt_top_n_logprobs,
            generated_text=None,
            generated_tokens=generated_tokens,
            generated_length=len(generated_tokens),
            acceptance_step_lengths=merge_lists("acceptance_step_lengths"),
            generated_log_probs=merge_lists("generated_log_probs"),
            generated_top_n_logprobs=merge_lists("generated_top_n_logprobs"),
            sampling_params=self.requests[0].sampling_params,
            policy_epoch=policy_epoch,
            kv_cache_epoch=kv_cache_epoch,
            ttft=ttft,
            tpot=merge_lists("tpot"),
            status=self.requests[-1].status,
            finish_reason=self.requests[-1].finish_reason,
            latency=self.latency,
            events=merge_lists("events"),
            routing_indices=routing_indices,
            routing_token_offset=routing_token_offset,
            block_size_tokens=self.requests[0].block_size_tokens,
            enable_prefix_caching=self.requests[0].enable_prefix_caching,
            block_hash_salt=self.requests[0].block_hash_salt,
            precomputed_block_hashes=self.requests[0].precomputed_block_hashes,
            num_cached_tokens=self.requests[0].num_cached_tokens,
            disaggregated_params=disaggregated_params,
        )

        return request


@dataclass
class FinishedRequestRecord:
    """Per-request metadata, outside of the RESTful reply, used by the stager and snapshots."""

    policy_epoch: Optional[list[tuple[int, int]]]
    kv_cache_epoch: Optional[list[tuple[int, int]]]
    num_evictions: int
    num_tokens_to_generate: Optional[int] = None
    finish_reason: Optional[str] = None
    payload: Optional["OffloadedRequestPayload"] = None

    @classmethod
    def from_request(cls, request: "DynamicInferenceRequest") -> "FinishedRequestRecord":
        """Build the request's non-RESTful metadata from a finished request."""
        params = request.sampling_params
        # Epoch stamps exist only while the engine has a generation epoch set.
        record = cls(
            policy_epoch=(
                None if request.policy_epoch is None else [tuple(b) for b in request.policy_epoch]
            ),
            kv_cache_epoch=(
                None
                if request.kv_cache_epoch is None
                else [tuple(b) for b in request.kv_cache_epoch]
            ),
            num_evictions=sum(
                1 for event in request.events if event.type is DynamicInferenceEventType.EVICT
            ),
            num_tokens_to_generate=None if params is None else params.num_tokens_to_generate,
            finish_reason=request.finish_reason,
        )
        return record


@dataclass
class OffloadedRequestPayload:
    """A finished request's per-token payload, kept off the RESTful reply by payload offload.

    Self-contained: a consumer can rebuild the served sequence from it alone,
    keyed by the request uid (the OpenAI response id). The top-N scores and the
    per-step token counts also stay on the reply; they ride here for a resume.

    ``prompt_tokens`` is the prompt the model ran on, as the request's host tensor (shared
    with the request, so read-only; a tensor, so left out of ``==``). For a VLM request that
    is the *expanded* sequence (one media token per projected embedding), which is what a
    trainer needs. ``media_tensors`` is
    ``None`` for text-only requests; otherwise it holds host copies of what the vision
    encoder consumed (``imgs`` as packed patches ``[1, total_patches, C*P*P]`` on the
    HTTP path, ``imgs_sizes``, and ``num_frames`` / ``num_tiles`` when present), so a
    trainer can project the same media the policy generated against.
    """

    prompt_tokens: torch.Tensor = field(compare=False)
    generated_token_ids: list[int]
    generated_log_probs: Optional[list[float]]
    prompt_log_probs: Optional[list[float]]
    routing_indices: Optional[np.ndarray]
    media_tensors: Optional[Dict[str, torch.Tensor]] = None
    # Absolute token position of routing_indices' first row; see
    # DynamicInferenceRequest.routing_token_offset.
    routing_token_offset: int = 0
    prompt_top_n_logprobs: Optional[List[Dict[str, float]]] = None
    generated_top_n_logprobs: Optional[List[Dict[str, float]]] = None
    acceptance_step_lengths: List[int] = field(default_factory=list)

    @classmethod
    def from_request(cls, request: "DynamicInferenceRequest") -> "OffloadedRequestPayload":
        """Copy the payload off a finished (merged) request as plain host-side values.

        Side effect: replaces ``request.prompt_tokens`` and ``request.media_tensors`` with
        their host copies, so one device-to-host copy serves both this payload and every
        later host-side read of the finished request (its reply and the caller's result),
        and a finished request kept alive while its payload is staged holds no device memory.
        """

        def to_plain_list(value):
            if value is None:
                return None
            if isinstance(value, torch.Tensor):
                return value.cpu().tolist()
            return list(value)

        if isinstance(request.prompt_tokens, torch.Tensor):
            # One device-to-host copy serves both the payload and the wire reply.
            request.prompt_tokens = request.prompt_tokens.cpu()
        if request.media_tensors is not None:
            # VLM media (e.g. ``imgs``) stays on the device after the vision encoder ran.
            request.media_tensors = {
                name: tensor.detach().cpu()
                for name, tensor in request.media_tensors.items()
                if tensor is not None
            }
        return cls(
            prompt_tokens=request.prompt_tokens,
            generated_token_ids=list(request.generated_tokens),
            generated_log_probs=to_plain_list(request.generated_log_probs),
            prompt_log_probs=to_plain_list(request.prompt_log_probs),
            routing_indices=request.routing_indices,
            routing_token_offset=request.routing_token_offset,
            media_tensors=(None if request.media_tensors is None else dict(request.media_tensors)),
            prompt_top_n_logprobs=to_plain_list(request.prompt_top_n_logprobs),
            generated_top_n_logprobs=to_plain_list(request.generated_top_n_logprobs),
            acceptance_step_lengths=list(request.acceptance_step_lengths),
        )


@dataclass(frozen=True)
class RequestPayloadStageResult:
    """A custody acknowledgement and opaque metadata for the served response."""

    response_metadata: Dict[str, Any] = field(default_factory=dict)


class RequestPayloadStager(Protocol):
    """Protocol to handle offloading of request payloads to a storage backend.

    The engine calls ``stage()`` on a worker thread (``asyncio.to_thread``), one call
    per completed request, so implementations must follow these rules:

    * Calls run concurrently with each other, so ``stage()`` must be thread-safe.
    * Calls share the event loop's default thread pool. A write that blocks for a long
      time holds a pool thread, so many slow writes can use up the pool and delay other
      ``to_thread`` work.
    * ``stage()`` must use only its arguments and the stager's own state. It must not
      touch engine state, the engine's ZMQ sockets, or anything else owned by the engine
      loop's thread.

    With disaggregated inference, a prefill engine also calls ``stage()`` once per request
    it hands off to a decode engine, with ``handoff=True``. The handoff is not a
    completion: the payload covers only what the prefill engine ran, and its MoE routing
    (``routing_indices``, from ``routing_token_offset``) is the prompt's only record, since
    the handoff carries none. The engine does not wait for the call, and ignores its
    result. The decode engine's completion is staged as usual, with routing from the
    prompt's end, under the same ``uid``.
    """

    def stage(
        self,
        uid: str,
        payload: OffloadedRequestPayload,
        *,
        finished_metadata: FinishedRequestRecord,
        offload_params: Optional[Dict[str, Any]] = None,
        handoff: bool = False,
    ) -> Optional[RequestPayloadStageResult]:
        """Stage a payload, or return ``None`` to keep it on the normal reply path."""
        ...


@dataclass(frozen=True)
class LiveRequestSnapshot:
    """Snapshot of a live request, allowing for its later resumption.

    A snapshot carries no media; resuming a multimodal request requires resubmitting the
    same media so the expanded prompt the boundaries were counted on is reproduced."""

    uid: str
    request_id: int
    offload_params: Optional[Dict[str, Any]]
    payload: OffloadedRequestPayload
    record: FinishedRequestRecord

    @classmethod
    def from_record(
        cls,
        record: "DynamicInferenceRequestRecord",
        *,
        routing_indices: Optional[np.ndarray] = None,
    ) -> "LiveRequestSnapshot":
        """Copy a live record's merged state; the record itself is left untouched."""
        merged = record.merge()
        merged.media_tensors = None
        if routing_indices is not None:
            carried = [r.routing_indices for r in record.requests if r.routing_indices is not None]
            total_rows = _routing_end(
                len(merged.prompt_tokens) + len(merged.generated_tokens) - 1,
                merged.routing_token_offset,
            )
            merged.routing_indices = _merge_routing(
                [*carried, routing_indices], total_rows, merged.routing_token_offset
            )
        return cls(
            uid=merged.uid,
            request_id=merged.request_id,
            offload_params=merged.offload_params,
            payload=OffloadedRequestPayload.from_request(merged),
            record=FinishedRequestRecord.from_request(merged),
        )


# Request-metadata keys written by the chat endpoint when it defers prompt-prefix
# replacement. A RequestPromptPreparer may consume them before admission; the
# multimodal path also uses them to locate the splice after media expansion.
PREFIX_TEMPLATE_TOKEN_IDS_FIELD = "template_prefix_token_ids"
PREFIX_EOS_TOKEN_ID_FIELD = "eos_token_id"

# Reserved fields used to defer multimodal prefix stitching until after
# media-token expansion. The HTTP endpoint validates client offload metadata
# before adding these reserved keys, so clients cannot forge them.
PREFIX_EXPANDED_TOKEN_COUNT_FIELD = "_prefix_expanded_token_count"
PREFIX_MEDIA_COUNT_FIELD = "_prefix_media_count"

# Reserved field a RequestPromptPreparer writes, as ``ResumedGeneration.to_wire()``,
# to resume a generation at admission; the engine pops it before the request keeps its params.
RESUMED_GENERATION_FIELD = "_resumed_generation"


@dataclass
class ResumedGeneration:
    """Generated tokens a request already holds when it is admitted."""

    token_ids: List[int]
    num_tokens_to_generate: int
    log_probs: Optional[List[float]] = None
    prompt_log_probs: Optional[List[float]] = None
    policy_epoch: Optional[List[Tuple[int, int]]] = None
    kv_cache_epoch: Optional[List[Tuple[int, int]]] = None
    num_evictions: int = 0
    finish_reason: Optional[str] = None
    prompt_top_n_logprobs: Optional[List[Dict[str, float]]] = None
    generated_top_n_logprobs: Optional[List[Dict[str, float]]] = None
    acceptance_step_lengths: List[int] = field(default_factory=list)
    routing_indices: Optional[np.ndarray] = None
    # Absolute token position of routing_indices' first row; see
    # DynamicInferenceRequest.routing_token_offset.
    routing_token_offset: int = 0

    def __post_init__(self):
        tokens, budget = self.token_ids, self.num_tokens_to_generate
        if not all(type(t) is int for t in tokens):
            raise ValueError("resumed generation holds non-integer tokens")
        if type(budget) is not int or budget < 0:
            raise ValueError("resumed generation has a malformed budget")
        if type(self.num_evictions) is not int or self.num_evictions < 0:
            raise ValueError("resumed generation has a malformed eviction count")
        if len(tokens) > budget:
            raise ValueError(
                f"resumed generation holds {len(tokens)} tokens over a budget of {budget}"
            )
        if self.log_probs is not None and len(self.log_probs) != len(tokens):
            raise ValueError(
                "resumed generation has log probs and tokens of different lengths, "
                f"{len(self.log_probs)} and {len(tokens)}"
            )
        if self.finish_reason not in (None, "stop", "length"):
            raise ValueError("resumed generation has a malformed finish reason")
        for name, scores in (
            ("prompt", self.prompt_top_n_logprobs),
            ("generated", self.generated_top_n_logprobs),
        ):
            if scores is not None and not all(isinstance(entry, dict) for entry in scores):
                raise ValueError(f"resumed generation has malformed {name} top-N log probs")
        top_n = self.generated_top_n_logprobs
        if top_n is not None and len(top_n) != len(tokens):
            raise ValueError(
                "resumed generation has top-N log probs and tokens of different lengths, "
                f"{len(top_n)} and {len(tokens)}"
            )
        steps = self.acceptance_step_lengths
        if not all(type(s) is int and s > 0 for s in steps) or sum(steps) > len(tokens):
            raise ValueError("resumed generation has malformed acceptance step lengths")
        routing = self.routing_indices
        if routing is not None and not (isinstance(routing, np.ndarray) and routing.ndim == 3):
            raise ValueError("resumed generation has malformed routing indices")
        if type(self.routing_token_offset) is not int or self.routing_token_offset < 0:
            raise ValueError("resumed generation has a malformed routing offset")
        for name, boundaries in (
            ("policy_epoch", self.policy_epoch),
            ("kv_cache_epoch", self.kv_cache_epoch),
        ):
            if boundaries is None:
                continue
            if not (
                boundaries
                and all(len(b) == 2 and all(type(v) is int for v in b) for b in boundaries)
            ):
                raise ValueError(f"resumed generation has malformed {name} boundaries")
            if boundaries[0][0] != 0:
                raise ValueError(
                    f"resumed generation has {name} boundaries that do not start at admission"
                )
            positions = [position for position, _ in boundaries[1:]]
            if positions != sorted(positions):
                raise ValueError(f"resumed generation has {name} boundaries out of order")

    @classmethod
    def from_snapshot(cls, snapshot: "LiveRequestSnapshot") -> "ResumedGeneration":
        """The resume of a live request from the engine's snapshot of it."""
        payload, record = snapshot.payload, snapshot.record

        def as_list(values):
            return None if values is None else list(values)

        return cls(
            token_ids=[int(t) for t in payload.generated_token_ids],
            num_tokens_to_generate=record.num_tokens_to_generate,
            log_probs=as_list(payload.generated_log_probs),
            prompt_log_probs=as_list(payload.prompt_log_probs),
            policy_epoch=as_list(record.policy_epoch),
            kv_cache_epoch=as_list(record.kv_cache_epoch),
            num_evictions=record.num_evictions,
            finish_reason=record.finish_reason,
            prompt_top_n_logprobs=as_list(payload.prompt_top_n_logprobs),
            generated_top_n_logprobs=as_list(payload.generated_top_n_logprobs),
            acceptance_step_lengths=list(payload.acceptance_step_lengths),
            routing_indices=payload.routing_indices,
            routing_token_offset=payload.routing_token_offset,
        )

    def to_wire(self) -> Dict[str, Any]:
        """The msgpack form MP rank zero broadcasts."""

        def top_n(scores):
            if scores is None:
                return None
            return [{token: float(score) for token, score in entry.items()} for entry in scores]

        return {
            "token_ids": list(self.token_ids),
            "num_tokens_to_generate": self.num_tokens_to_generate,
            "log_probs": None if self.log_probs is None else [float(v) for v in self.log_probs],
            "prompt_log_probs": (
                None if self.prompt_log_probs is None else [float(v) for v in self.prompt_log_probs]
            ),
            "policy_epoch": (
                None if self.policy_epoch is None else [list(b) for b in self.policy_epoch]
            ),
            "kv_cache_epoch": (
                None if self.kv_cache_epoch is None else [list(b) for b in self.kv_cache_epoch]
            ),
            "num_evictions": self.num_evictions,
            "finish_reason": self.finish_reason,
            "prompt_top_n_logprobs": top_n(self.prompt_top_n_logprobs),
            "generated_top_n_logprobs": top_n(self.generated_top_n_logprobs),
            "acceptance_step_lengths": list(self.acceptance_step_lengths),
            "routing_indices": (
                None if self.routing_indices is None else serialize_ndarray(self.routing_indices)
            ),
            "routing_token_offset": self.routing_token_offset,
        }

    @classmethod
    def from_wire(cls, obj: Dict[str, Any]) -> "ResumedGeneration":
        """Rebuild the broadcast form."""

        def boundaries(name):
            value = obj[name]
            return None if value is None else [tuple(boundary) for boundary in value]

        try:
            return cls(
                token_ids=list(obj["token_ids"]),
                num_tokens_to_generate=obj["num_tokens_to_generate"],
                log_probs=obj["log_probs"],
                prompt_log_probs=obj["prompt_log_probs"],
                policy_epoch=boundaries("policy_epoch"),
                kv_cache_epoch=boundaries("kv_cache_epoch"),
                num_evictions=obj["num_evictions"],
                finish_reason=obj["finish_reason"],
                prompt_top_n_logprobs=obj["prompt_top_n_logprobs"],
                generated_top_n_logprobs=obj["generated_top_n_logprobs"],
                acceptance_step_lengths=list(obj["acceptance_step_lengths"]),
                routing_indices=(
                    None
                    if obj["routing_indices"] is None
                    else deserialize_ndarray(obj["routing_indices"])
                ),
                routing_token_offset=obj["routing_token_offset"],
            )
        except (KeyError, TypeError) as unreadable:
            raise ValueError(
                f"resumed generation wire is malformed: {type(unreadable).__name__}: {unreadable}"
            ) from unreadable


@dataclass(frozen=True)
class RequestPromptPreparationResult:
    """The resolved engine prompt and opaque parameters that describe it."""

    prompt: Union[str, List[int], torch.Tensor]
    offload_params: Optional[Dict[str, Any]] = None


class RequestPromptPreparer(Protocol):
    """Protocol for resolving an exact prompt before engine admission.

    The preparer runs on the model-parallel coordinator before the request is
    broadcast, i.e. before ``DynamicInferenceEngine.add_request`` tokenizes or expands
    anything. For a multimodal request ``prompt`` is therefore the *compact* render
    (one media token per image/video, as the chat endpoint tokenized it) and the
    returned prompt must stay in that space: ``_build_vlm_request`` expands every
    media token it finds, so a prefix spliced in already-expanded form would be
    expanded a second time and fail the placeholder-count check. Consumers that
    store previous turns splice their exact tokens (``OffloadedRequestPayload.
    prompt_tokens`` plus ``generated_token_ids``) the same way for text and
    multimodal requests. When ``PREFIX_MEDIA_COUNT_FIELD`` is present, they must also
    return the length of that exact prefix as ``PREFIX_EXPANDED_TOKEN_COUNT_FIELD`` so
    the engine expands only the tokens after it. A preparer that resumes a generation
    puts ``ResumedGeneration.to_wire()`` under ``RESUMED_GENERATION_FIELD``; its epoch
    boundaries are the engine's own, counted on the expanded prompt the engine ran.
    """

    def prepare_prompt(
        self,
        prompt: Union[str, List[int], torch.Tensor],
        *,
        offload_params: Optional[Dict[str, Any]] = None,
    ) -> RequestPromptPreparationResult:
        """Return the engine prompt and metadata that describe that prompt."""
        ...


@dataclass(kw_only=True)
class VLMInferenceRequest(InferenceRequest):
    """Class for a VLM inference request"""

    num_img_embeddings_per_tile: int
    imgs: torch.Tensor
    num_tiles: torch.Tensor
    decoder_seq_length: int


@dataclass(kw_only=True)
class DynamicVLMInferenceRequest(DynamicInferenceRequest, VLMInferenceRequest):
    """Dynamic inference request for VLM models.

    Combines DynamicInferenceRequest (for dynamic batching) with VLMInferenceRequest
    (for multimodal fields). Also stores pre-computed image embeddings and the image
    token mask produced by expand_image_tokens.
    """

    image_embeddings: Optional[torch.Tensor] = None  # [seq_img, 1, hidden]
    image_token_mask: Optional[torch.Tensor] = None  # 1D, -1=text, >=0=image index
    imgs_sizes: Optional[torch.Tensor] = None
    num_frames: Optional[torch.Tensor] = None
    video_frame_indices: Optional[List[List[int]]] = None
    video_fps: Optional[List[float]] = None
    media_tokens_preexpanded: bool = False
    media_block_hash_index: Optional[Dict[int, str]] = None
    media_hash_keychain: Optional[Tuple[str, ...]] = None
    """Per-item media hashes before preprocessing; the key of the vision embedding cache."""
    deferred_image_embedding_count: Optional[int] = None
    """Embedding count of an image request admitted without encoding; the engine encodes it
    together with the other waiting requests right before prefill and clears this afterwards."""
