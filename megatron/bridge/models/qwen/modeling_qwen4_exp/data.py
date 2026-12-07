# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Prepare packed vision-language conversations for the Qwen4 SFT forward step."""

import argparse
import json
from pathlib import Path

import torch

_VISUAL_FIELDS = ("pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw")


def load_processor(source, *, revision=None, trust_remote_code=False):
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(
        source, revision=revision, trust_remote_code=trust_remote_code
    )


def _messages(document, directory):
    # The processor understands URLs and local media files. Resolve local paths
    # relative to their JSONL shard so jobs can launch from any directory.
    result = []
    for message in document["messages"]:
        content = message["content"]
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        items = []
        for part in content:
            item = dict(part)
            kind = item["type"]
            if kind in ("image", "video"):
                value = item.get("url", item.get(kind, item.get("path")))
                if not isinstance(value, str):
                    raise ValueError(f"Expected a file path or URL for {kind}")
                if "://" not in value and not value.startswith("data:"):
                    value = str(directory / value)
                item = {"type": kind, "url": value}
            elif kind != "text":
                raise ValueError(f"Unsupported Qwen4 SFT content type {kind}")
            items.append(item)
        result.append({**message, "content": items})
    return result


def _assistant_mask(ids, tokenizer, expected_turns):
    # Qwen's shipped templates need not contain Jinja generation blocks. Match
    # their tokenized turn markers after image/video placeholder expansion.
    begin = tokenizer.convert_tokens_to_ids("<|im_start|>")
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    assistant = tokenizer.encode("assistant\n", add_special_tokens=False)
    if begin == end or not assistant:
        raise ValueError("Expected Qwen chat turn markers")
    starts = ids.eq(begin).nonzero().flatten().tolist()
    ends = ids.eq(end).nonzero().flatten().tolist()
    if len(starts) != len(ends):
        raise ValueError("Unbalanced Qwen chat turn markers")
    mask = torch.zeros_like(ids, dtype=torch.bool)
    turns = 0
    for index, (first, last) in enumerate(zip(starts, ends)):
        if not first < last or (index and first <= ends[index - 1]):
            raise ValueError("A chat message contains an embedded turn marker")
        content = first + 1 + len(assistant)
        if ids[first + 1 : content].tolist() == assistant:
            mask[content : last + 1] = True
            turns += 1
    if turns != expected_turns or not turns:
        raise ValueError("Rendered assistant turns do not match the source conversation")
    return mask


def encode_document(processor, document, directory):
    """Render once with the release processor, preserving image and video token order."""
    messages = _messages(document, directory)
    encoded = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=False, return_dict=True, return_tensors="pt"
    )
    ids = encoded["input_ids"].squeeze(0)
    if ids.ndim != 1:
        raise ValueError("Each SFT document must render to one sequence")
    mask = _assistant_mask(
        ids, processor.tokenizer, sum(m["role"] == "assistant" for m in messages)
    )
    # Assistant-supplied media is an input feature, never a next-token target.
    for special in ("<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>"):
        mask &= ids.ne(processor.tokenizer.convert_tokens_to_ids(special))
    visual = {key: encoded[key] for key in _VISUAL_FIELDS if key in encoded}
    return ids, mask, visual


def pack_documents(documents, *, capacity, cp_size, pad_id):
    """Align each document for zigzag CP, with genuine and padded cumulative lengths."""
    if not documents or cp_size <= 0 or capacity <= 0 or capacity % (2 * cp_size):
        raise ValueError("Pack capacity must be a positive multiple of twice CP")
    alignment = 2 * cp_size
    ids = torch.full((1, capacity), pad_id, dtype=torch.long)
    labels = torch.zeros_like(ids)
    loss_mask = torch.zeros_like(ids, dtype=torch.float)
    real = [0]
    padded = [0]
    visual = {}
    for tokens, assistant, features in documents:
        size = tokens.numel()
        offset = padded[-1]
        next_offset = offset + (size + alignment - 1) // alignment * alignment
        if size < 2 or next_offset > capacity:
            raise ValueError(
                f"Document length {size} does not fit at offset {offset} in {capacity}"
            )
        ids[0, offset : offset + size] = tokens
        labels[0, offset : offset + size - 1] = tokens[1:]
        loss_mask[0, offset : offset + size - 1] = assistant[1:]
        for key, value in features.items():
            visual.setdefault(key, []).append(value)
        real.append(real[-1] + size)
        padded.append(next_offset)
    # The full fixed row belongs to the last document's aligned allocation.
    padded[-1] = capacity
    cu = torch.tensor(real, dtype=torch.int32)
    cu_padded = torch.tensor(padded, dtype=torch.int32)
    longest = max(b - a for a, b in zip(padded, padded[1:]))
    return {
        "input_ids": ids,
        "labels": labels,
        "loss_mask": loss_mask,
        "cu_seqlens_q": cu,
        "cu_seqlens_kv": cu,
        "cu_seqlens_q_padded": cu_padded,
        "cu_seqlens_kv_padded": cu_padded,
        "max_seqlen_q": longest,
        "max_seqlen_kv": longest,
        "visual_inputs": {key: torch.cat(parts) for key, parts in visual.items()},
    }


class ChatPacks:
    """Index JSONL by byte offset; one record is one pack or one conversation."""

    def __init__(self, path, processor, capacity, cp_size):
        self.path = Path(path)
        self.processor = processor
        self.capacity = capacity
        self.cp_size = cp_size
        offsets = []
        with self.path.open("rb") as handle:
            while True:
                pos = handle.tell()
                line = handle.readline()
                if not line:
                    break
                if line.strip():
                    offsets.append(pos)
        if not offsets:
            raise ValueError(f"Empty conversation dataset {path}")
        self.offsets = offsets

    def __getitem__(self, index):
        with self.path.open("rb") as handle:
            handle.seek(self.offsets[index % len(self.offsets)])
            row = json.loads(handle.readline())
        documents = row.get("documents", [row])
        encoded = [encode_document(self.processor, d, self.path.parent) for d in documents]
        return pack_documents(
            encoded,
            capacity=self.capacity,
            cp_size=self.cp_size,
            pad_id=self.processor.tokenizer.pad_token_id,
        )


def write_fixture(processor, path, length):
    """Write one image conversation whose rendered sequence has exactly the requested length."""
    from PIL import Image

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    picture = path.with_name(path.stem + "-red.png")
    if path.exists() or picture.exists():
        raise FileExistsError("Choose a fresh path for the fixture and its image")
    Image.new("RGB", (96, 96), color=(255, 0, 0)).save(picture)
    content = [{"type": "image", "url": picture.name}, {"type": "text", "text": ""}]
    row = {
        "messages": [
            {"role": "user", "content": content},
            {"role": "assistant", "content": "The image is red."},
        ]
    }
    repetitions = 0
    for _ in range(5):
        content[1]["text"] = (
            "Read the following observations." + " red" * repetitions + " What color is the image?"
        )
        ids, _, visual = encode_document(processor, row, path.parent)
        gap = length - ids.numel()
        if gap == 0:
            if "pixel_values" not in visual:
                raise ValueError("Processor omitted the fixture's image")
            image_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
            if length >= 131072 and repetitions < 100001:
                raise ValueError("Fixture needs more than 100000 ordinary text tokens")
            if length >= 131072 and int(ids.ne(image_id).sum()) <= 100000:
                raise ValueError("Processor produced fewer than 100001 non-image tokens")
            with path.open("x") as handle:
                handle.write(json.dumps(row) + "\n")
            return
        repetitions += gap
        if repetitions < 0:
            break
    raise ValueError(f"Could not render a fixture with exactly {length} tokens")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=write_fixture.__doc__)
    parser.add_argument("--hf-model", required=True)
    parser.add_argument("--hf-revision")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--output", required=True)
    parser.add_argument("--length", type=int, default=131072)
    args = parser.parse_args()
    write_fixture(
        load_processor(
            args.hf_model, revision=args.hf_revision, trust_remote_code=args.trust_remote_code
        ),
        args.output,
        args.length,
    )
