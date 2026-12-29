# Ported from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c0d0e9aed1c15cbcf44d53eca6ba6c5d0dec2a0c/src/megatron/bridge/data/sources/hf_adapters.py
# Source license: Apache-2.0.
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

"""Schema adapters for already-loaded Hugging Face datasets."""

import io
import json
import re
from array import array
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from megatron.bridge.data.token_utils import json2token
from megatron.bridge.utils.common import resolve_path

HFDatasetAdapter = Callable[[Mapping[str, Any], Mapping[str, Any]], dict[str, Any] | None]

# Adapters only translate source-specific columns into canonical SFT rows. They
# deliberately do not render chat templates or tokenize; the selected shared
# preprocessing config owns those model semantics for both dataset backends.


def _prompt_completion_example(
    prompt: str, completion: str, original_answers: list[str] | None = None
) -> dict[str, Any]:
    example: dict[str, Any] = {"prompt": prompt, "completion": completion}
    if original_answers is not None:
        example["original_answers"] = original_answers
    return example


def _native_conversation_adapter(
    example: Mapping[str, Any], kwargs: Mapping[str, Any]
) -> dict[str, Any]:
    columns = {
        key: str(kwargs.get(f"{key}_column", key))
        for key in ("messages", "conversation", "conversations")
    }
    schema_columns = set(columns.values())
    adapted = {key: value for key, value in example.items() if key not in schema_columns}
    # Preserve every schema field so preprocessing can distinguish selected text
    # columns from ambiguous chat rows. Renaming must not overwrite another field.
    seen_columns: set[str] = set()
    for key, source_column in columns.items():
        if source_column not in example or source_column in seen_columns:
            continue
        seen_columns.add(source_column)
        value = example[source_column]
        if value is not None and adapted.get(key) is not None:
            raise ValueError(
                f"Native HF adaptation would overwrite populated conversation column {key!r}."
            )
        if value is not None or key not in adapted:
            adapted[key] = value
    return adapted


def _coderforge_json_list(example: Mapping[str, Any], field_name: str) -> list[dict[str, Any]]:
    value = example.get(field_name)
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as error:
            raise ValueError(f"CoderForge {field_name} must contain valid JSON.") from error
    if not isinstance(value, list) or not all(isinstance(item, Mapping) for item in value):
        raise ValueError(f"CoderForge {field_name} must decode to a list of dictionaries.")
    return [dict(item) for item in value]


def _coderforge_adapter(example: Mapping[str, Any], _: Mapping[str, Any]) -> dict[str, Any]:
    messages = _coderforge_json_list(example, "messages")
    tools = _coderforge_json_list(example, "tools")
    metadata = {
        key: value for key, value in example.items() if key not in {"messages", "tools", "image"}
    }
    if example.get("image") is not None:
        # CoderForge's image column names the trajectory's execution image; it
        # is metadata, not visual input for a multimodal processor.
        metadata["environment_image"] = example["image"]
    return {"messages": messages, "tools": tools, **metadata}


def _squad_adapter(example: Mapping[str, Any], _: Mapping[str, Any]) -> dict[str, Any]:
    answers = example["answers"]["text"]
    prompt = f"Context: {example['context']} Question: {example['question']} Answer:"
    return _prompt_completion_example(prompt, answers[0], list(answers))


def _gsm8k_adapter(example: Mapping[str, Any], _: Mapping[str, Any]) -> dict[str, Any]:
    answer = str(example["answer"])
    final_answer = answer.split("####")[-1].strip() if "####" in answer else answer.strip()
    return _prompt_completion_example(
        f"Question: {example['question']} Answer:", answer, [final_answer]
    )


def _openmathinstruct2_adapter(example: Mapping[str, Any], _: Mapping[str, Any]) -> dict[str, Any]:
    return _prompt_completion_example(
        f"Problem: {example['problem']} Solution:",
        str(example["generated_solution"]),
        [str(example["expected_answer"])],
    )


def _strip_intermediate_boxed(text: str) -> str:
    marker = r"\boxed{"
    result: list[str] = []
    offset = 0
    while offset < len(text):
        index = text.find(marker, offset)
        if index == -1:
            result.append(text[offset:])
            break
        result.append(text[offset:index])
        depth = 0
        end = -1
        for cursor in range(index + len(marker) - 1, len(text)):
            if text[cursor] == "{":
                depth += 1
            elif text[cursor] == "}":
                depth -= 1
                if depth == 0:
                    end = cursor
                    break
        if end == -1:
            result.append(text[index:])
            break
        result.append(text[index + len(marker) : end])
        offset = end + 1
    return "".join(result)


def _openmathinstruct2_thinking_adapter(
    example: Mapping[str, Any], _: Mapping[str, Any]
) -> dict[str, Any]:
    solution = str(example["generated_solution"])
    expected_answer = str(example["expected_answer"])
    marker = r"\boxed{"
    index = solution.rfind(marker)
    if index != -1:
        depth = 0
        end = -1
        for cursor in range(index + len(marker) - 1, len(solution)):
            if solution[cursor] == "{":
                depth += 1
            elif solution[cursor] == "}":
                depth -= 1
            if depth == 0:
                end = cursor
                break
        thinking = (
            re.sub(r"\$?\s*$", "", solution[:index]).rstrip() if end != -1 else solution.rstrip()
        )
    else:
        thinking = solution.rstrip()
    reasoning = _strip_intermediate_boxed(thinking)
    return {
        "messages": [
            {"role": "user", "content": example["problem"]},
            {
                "role": "assistant",
                # Chat templates read reasoning from ``reasoning_content``; gpt-oss templates read ``thinking``.
                "thinking": reasoning,
                "reasoning_content": reasoning,
                "content": f"#### {expected_answer}",
            },
        ],
        "original_answers": [expected_answer],
    }


def _rdr_adapter(example: Mapping[str, Any], kwargs: Mapping[str, Any]) -> dict[str, Any]:
    prompt = str(kwargs.get("prompt", "Describe this image."))
    return {
        "conversation": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": example["image"]},
                    {"type": "text", "text": prompt},
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": example["text"]}]},
        ]
    }


def _cord_v2_adapter(example: Mapping[str, Any], kwargs: Mapping[str, Any]) -> dict[str, Any]:
    ground_truth = json.loads(example["ground_truth"])
    if "gt_parses" in ground_truth:
        gt_jsons = ground_truth["gt_parses"]
    else:
        gt_jsons = [ground_truth["gt_parse"]]
    # Dataset adaptation runs independently on pipeline stages and after RNG
    # restoration, so target selection must not depend on process-global state.
    text = json2token(gt_jsons[0], sort_json_key=True)
    prompt = str(kwargs.get("prompt", "Describe this image."))
    return {
        "conversation": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": example["image"]},
                    {"type": "text", "text": prompt},
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": text}]},
        ]
    }


def _medpix_adapter(example: Mapping[str, Any], kwargs: Mapping[str, Any]) -> dict[str, Any]:
    image = {"type": "image", "image": example["image_id"]}
    resize = {name: kwargs.get(name) for name in ("resized_height", "resized_width")}
    if any(value is not None for value in resize.values()):
        if any(
            not isinstance(value, int) or isinstance(value, bool) or value <= 0
            for value in resize.values()
        ):
            raise ValueError(
                "medpix resized_height and resized_width must both be positive integers."
            )
        image.update(resize)

    return {
        "conversation": [
            {"role": "user", "content": [image, {"type": "text", "text": example["question"]}]},
            {"role": "assistant", "content": [{"type": "text", "text": example["answer"]}]},
        ]
    }


def _raven_adapter(example: Mapping[str, Any], _: Mapping[str, Any]) -> dict[str, Any] | None:
    images = example.get("images", [])
    texts = example.get("texts", [])
    if not images or not texts or not isinstance(texts[0], Mapping):
        return None
    prompt = texts[0].get("user")
    answer = texts[0].get("assistant")
    if prompt is None or answer is None:
        return None
    content = [{"type": "image", "image": image} for image in images]
    content.append({"type": "text", "text": prompt})
    return {
        "conversation": [
            {"role": "user", "content": content},
            {"role": "assistant", "content": [{"type": "text", "text": answer}]},
        ]
    }


def _llava_video_adapter(
    example: Mapping[str, Any], kwargs: Mapping[str, Any]
) -> dict[str, Any] | None:
    video = example.get("video")
    turns = example.get("conversations", [])
    video_root_path = kwargs.get("video_root_path")
    if video in (None, "") or not turns or video_root_path is None:
        return None

    conversation: list[dict[str, Any]] = []
    added_video = False
    for turn in turns:
        role = turn.get("from")
        value = str(turn.get("value", ""))
        if not value:
            continue
        if role == "human":
            content: list[dict[str, Any]] = []
            if not added_video:
                video_path = resolve_path(Path(str(video_root_path)) / str(video))
                content.append({"type": "video", "path": str(video_path)})
                added_video = True
            prompt = (
                value.replace("<image>", "").replace("<video>", "").strip().lstrip("\n").rstrip()
            )
            content.append({"type": "text", "text": prompt})
            conversation.append({"role": "user", "content": content})
        elif role == "gpt":
            conversation.append(
                {"role": "assistant", "content": [{"type": "text", "text": value.strip()}]}
            )
    return {"conversation": conversation} if conversation else None


def _valor32k_avqa_adapter(
    example: Mapping[str, Any], kwargs: Mapping[str, Any]
) -> dict[str, Any] | None:
    data_root = kwargs.get("data_root")
    if data_root is None:
        raise ValueError("valor32k_avqa requires adapter_kwargs.data_root.")

    modality = str(example.get("modality", "audio-visual"))
    modality_filter = str(kwargs.get("modality_filter", "all"))
    if modality_filter != "all" and modality != modality_filter:
        return None

    root = Path(str(data_root))
    video_id = str(example["video_id"])
    video_path = root / "videos" / f"{video_id}.mp4"
    audio_path = root / "audio" / f"{video_id}.wav"
    has_video = video_path.exists()
    has_audio = audio_path.exists()
    if modality in {"visual", "audio-visual"} and not has_video:
        return None
    if modality in {"audio", "audio-visual"} and not has_audio:
        return None

    question = str(example["question"])
    options = list(example.get("options", []))
    if options:
        option_labels = "ABCD"
        option_text = "\n".join(
            f"{option_labels[index]}. {option}" for index, option in enumerate(options)
        )
        question = f"{question}\n{option_text}"

    correct_index = int(example.get("correct_answer_idx", 0))
    if options and correct_index < len(options):
        answer = str(options[correct_index])
    else:
        rephrased_answers = list(example.get("rephrased_answers", []))
        answer = str(rephrased_answers[0]) if rephrased_answers else ""

    user_content: list[dict[str, Any]] = []
    if has_video:
        user_content.append({"type": "video", "path": str(video_path)})
    user_content.append({"type": "text", "text": question})
    adapted = {
        "conversation": [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": [{"type": "text", "text": answer}]},
        ]
    }
    if has_audio:
        adapted["audio_path"] = str(audio_path)
        adapted["max_audio_duration"] = float(kwargs.get("max_audio_duration", 10.0))
    return adapted


def _decode_audio(audio: Any) -> tuple[Any, int]:
    if isinstance(audio, Mapping) and audio.get("array") is not None:
        return audio["array"], int(audio["sampling_rate"])
    if not isinstance(audio, Mapping):
        raise ValueError("Audio examples must contain a Hugging Face audio mapping.")
    import soundfile as sf

    if audio.get("bytes") is not None:
        waveform, sample_rate = sf.read(io.BytesIO(audio["bytes"]))
    elif audio.get("path") is not None:
        waveform, sample_rate = sf.read(audio["path"])
    else:
        raise ValueError("Audio example has neither bytes, path, nor array data.")
    if getattr(waveform, "ndim", 1) > 1:
        waveform = waveform.mean(axis=1)
    return waveform, int(sample_rate)


def _audio_adapter(example: Mapping[str, Any], kwargs: Mapping[str, Any]) -> dict[str, Any]:
    audio_column = str(kwargs.get("audio_column", "audio"))
    text_column = str(kwargs.get("text_column", "text"))
    prompt = str(kwargs.get("prompt", "Transcribe the audio clip."))
    text = str(example[text_column])
    if bool(kwargs.get("remove_text_spaces", True)):
        text = text.replace(" ", "")
    waveform, sample_rate = _decode_audio(example[audio_column])
    return {
        "conversation": [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio_url": "placeholder"},
                    {"type": "text", "text": prompt},
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": text}]},
        ],
        "audio": (waveform, sample_rate),
    }


def _cv17_adapter(example: Mapping[str, Any], kwargs: Mapping[str, Any]) -> dict[str, Any]:
    values = {
        "prompt": "Transcribe the Turkish audio clip.",
        "remove_text_spaces": False,
        "text_column": "transcription",
        **kwargs,
    }
    return _audio_adapter(example, values)


def prepare_hf_dataset_for_adapter(
    dataset: Any, *, adapter_name: str | None, adapter_kwargs: Mapping[str, Any] | None = None
) -> Any:
    """Apply dataset-level preparation required by a schema adapter."""
    if adapter_name not in {"cv17", "default_audio"} or not hasattr(dataset, "cast_column"):
        return dataset
    from datasets import Audio

    audio_column = str((adapter_kwargs or {}).get("audio_column", "audio"))
    return dataset.cast_column(audio_column, Audio(decode=False))


_ADAPTERS: dict[str, HFDatasetAdapter] = {
    "coderforge": _coderforge_adapter,
    "squad": _squad_adapter,
    "gsm8k": _gsm8k_adapter,
    "openmathinstruct2": _openmathinstruct2_adapter,
    "openmathinstruct2_thinking": _openmathinstruct2_thinking_adapter,
    "rdr": _rdr_adapter,
    "cord_v2": _cord_v2_adapter,
    "medpix": _medpix_adapter,
    "raven": _raven_adapter,
    "default_audio": _audio_adapter,
    "cv17": _cv17_adapter,
    "llava_video_178k": _llava_video_adapter,
    "valor32k_avqa": _valor32k_avqa_adapter,
}


def validate_hf_dataset_adapter(adapter_name: str | None) -> None:
    """Validate an optional registered Hugging Face schema adapter name."""
    if adapter_name is not None and adapter_name not in _ADAPTERS:
        raise ValueError(f"Unknown Hugging Face schema adapter: {adapter_name}")


def adapt_hf_dataset(
    dataset: Iterable[Mapping[str, Any]],
    *,
    adapter_name: str | None,
    adapter_kwargs: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Normalize an already-loaded dataset into canonical SFT examples.

    Args:
        dataset: Loaded Hugging Face rows.
        adapter_name: Optional registered schema adapter. Native conversation
            rows require no adapter.
        adapter_kwargs: Declarative adapter-specific options.

    Returns:
        Canonical text or multimodal conversation examples.
    """
    validate_hf_dataset_adapter(adapter_name)
    if adapter_name is None:
        adapter = _native_conversation_adapter
    else:
        adapter = _ADAPTERS[adapter_name]
    kwargs = adapter_kwargs or {}
    examples = [adapted for row in dataset if (adapted := adapter(row, kwargs)) is not None]
    if not examples:
        raise ValueError("Hugging Face source produced no examples after schema adaptation.")
    return examples


class LazyAdaptedHFDataset(Sequence):
    """Adapted rows of a loaded Hugging Face dataset, converted on access instead of held as Python objects.

    A loaded (non-streaming) Hugging Face dataset is memory-mapped Arrow, so its rows stay in the
    page cache that every process on a node shares. Only the indices of the rows the adapter keeps
    are held per process; each access adapts, and optionally ``transform``s, its row again.

    Args:
        dataset: A loaded, indexable Hugging Face dataset.
        adapter_name: Optional registered schema adapter, as for :func:`adapt_hf_dataset`.
        adapter_kwargs: Declarative adapter-specific options.
        transform: Optional function applied to each adapted row, e.g. SFT normalization.
    """

    def __init__(
        self,
        dataset: Any,
        *,
        adapter_name: str | None,
        adapter_kwargs: Mapping[str, Any] | None = None,
        transform: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        validate_hf_dataset_adapter(adapter_name)
        self._dataset = dataset
        self._adapter = (
            _native_conversation_adapter if adapter_name is None else _ADAPTERS[adapter_name]
        )
        self._adapter_kwargs = dict(adapter_kwargs or {})
        self._transform = transform
        # One pass over every row, as the eager path makes: it finds the rows the adapter keeps
        # and raises on a malformed row at load time rather than mid-training.
        self._indices = array(
            "q", (i for i, row in enumerate(dataset) if self._convert(row) is not None)
        )
        if not self._indices:
            raise ValueError("Hugging Face source produced no examples after schema adaptation.")

    def _convert(self, row: Mapping[str, Any]) -> dict[str, Any] | None:
        adapted = self._adapter(row, self._adapter_kwargs)
        if adapted is None or self._transform is None:
            return adapted
        return self._transform(adapted)

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        return self._convert(self._dataset[self._indices[index]])
