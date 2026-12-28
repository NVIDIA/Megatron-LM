# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Robust calibration dataset resolution and loading for Megatron-LM post-training tools.

Handles local files (.jsonl/.json/.parquet/.arrow, including gzip/zstd compressed JSONL),
local directories (Arrow save_to_disk, local HF mirrors matched case-insensitively by
<org>/<repo>, and plain directories of data shards), registered ModelOpt dataset names,
dataset combos (with optional offline local-root remapping), and HuggingFace Hub repo IDs.
"""

from __future__ import annotations

import copy
import json
import os
import random
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

_FILE_EXT_TO_BUILDER: dict[str, str] = {
    ".jsonl": "json",
    ".json": "json",
    ".parquet": "parquet",
    ".arrow": "arrow",
}
_COMPRESSED_JSONL_SUFFIXES: tuple[str, ...] = (".jsonl.gz", ".jsonl.zst", ".json.gz", ".json.zst")
_ARROW_DISK_MARKERS: tuple[str, ...] = ("dataset_info.json", "state.json", "dataset_dict.json")
_PATH_PREFIXES: tuple[str, ...] = ("/", "./", "../", "~")


@dataclass(frozen=True)
class ResolvedCalibrationSource:
    """Normalized description of a calibration dataset source."""

    kind: Literal["local_file", "local_arrow", "local_mirror", "local_dir", "registered", "combo", "hf_hub"]
    original: str
    path: Path | None = None
    builder: str | None = None
    data_files: list[str] | None = None
    registered_key: str | None = None
    combo_members: list[str] | None = None


def _file_builder_for_path(path: Path) -> str | None:
    """Return the HuggingFace datasets builder name for a data file path, or None."""
    lower = path.name.lower()
    if any(lower.endswith(sfx) for sfx in _COMPRESSED_JSONL_SUFFIXES):
        return "json"
    return _FILE_EXT_TO_BUILDER.get(path.suffix.lower())


def _looks_like_local_path(spec: str) -> bool:
    """Return True if ``spec`` looks like a filesystem path rather than an HF Hub ID."""
    if spec.startswith(_PATH_PREFIXES):
        return True
    lower = spec.lower()
    if any(lower.endswith(sfx) for sfx in _COMPRESSED_JSONL_SUFFIXES):
        return True
    if Path(spec).suffix.lower() in _FILE_EXT_TO_BUILDER:
        return True
    # Windows/POSIX explicit path with >1 separator (HF repo IDs are at most org/repo).
    if spec.count(os.sep) > 1 or (os.altsep and spec.count(os.altsep) > 1):
        return True
    return False


def _match_registered_mirror(
    directory: Path,
    supported_datasets: dict[str, Any],
) -> str | None:
    """Match a local HF dataset mirror directory case-insensitively to a registered key.

    Prefers matching ``<parent>/<name>`` against each registered dataset's HF ``config["path"]``
    (e.g. ``/hf-local/nvidia/Nemotron-Post-Training-Dataset-v2`` -> ``nemotron-post-training-dataset-v2``)
    so unrelated local directories whose basename happens to collide with short keys like ``c4``
    or ``cnn_dailymail`` are not misclassified.
    """
    resolved = directory.resolve()
    parent_and_name = f"{resolved.parent.name}/{resolved.name}".lower()
    name_lower = resolved.name.lower()

    # Pass 1: exact case-insensitive <org>/<repo> match against registered HF path.
    for key, entry in supported_datasets.items():
        hf_path = str(entry.get("config", {}).get("path", "")).lower()
        if "/" in hf_path and hf_path == parent_and_name:
            return key

    # Pass 2: basename match only if the directory looks like a real HF mirror
    # (e.g. contains README.md or a matching config subdir, rather than arbitrary local shards).
    for key, entry in supported_datasets.items():
        cfg = entry.get("config", {})
        hf_path = str(cfg.get("path", "")).lower()
        hf_repo = hf_path.rsplit("/", 1)[-1]
        if name_lower not in (key.lower(), hf_repo):
            continue
        cfg_name = cfg.get("name")
        has_cfg_subdir = bool(cfg_name) and (resolved / str(cfg_name)).is_dir()
        has_hf_metadata = (resolved / "README.md").is_file() or (resolved / ".gitattributes").is_file()
        if has_cfg_subdir or has_hf_metadata:
            return key

    return None


def _collect_dir_data_files(directory: Path) -> tuple[str | None, list[str]]:
    """Find supported data files inside a local directory (top-level or one level under data/)."""
    search_dirs = [directory]
    data_subdir = directory / "data"
    if data_subdir.is_dir():
        search_dirs.append(data_subdir)

    by_builder: dict[str, list[str]] = {}
    for search_dir in search_dirs:
        for entry in sorted(search_dir.iterdir()):
            if not entry.is_file() or entry.name.startswith("."):
                continue
            builder = _file_builder_for_path(entry)
            if builder is not None:
                by_builder.setdefault(builder, []).append(str(entry))

    if not by_builder:
        return None, []
    # Prefer parquet > arrow > json if mixed metadata JSON files sit alongside shards.
    for preferred in ("parquet", "arrow", "json"):
        if preferred in by_builder:
            return preferred, sorted(by_builder[preferred])
    builder, files = next(iter(by_builder.items()))
    return builder, sorted(files)


def resolve_calibration_source(
    dataset_path_or_name: str,
    *,
    supported_datasets: dict[str, Any] | None = None,
    dataset_combos: dict[str, list[str]] | None = None,
    local_root: str | Path | None = None,
) -> ResolvedCalibrationSource:
    """Resolve a dataset specification into a deterministic loading strategy.

    Args:
        dataset_path_or_name: Local file path, local directory path, registered dataset name,
            dataset combo name, or HuggingFace Hub dataset ID.
        supported_datasets: Optional registry map (defaults to ModelOpt's ``SUPPORTED_DATASET_CONFIG``).
        dataset_combos: Optional combo map (defaults to ModelOpt's ``DATASET_COMBOS``).
        local_root: Optional local HF mirror root (e.g. ``/hf-local``) used to remap combo
            members for offline execution.

    Raises:
        FileNotFoundError: If ``dataset_path_or_name`` looks like a local path that does not exist.
        ValueError: If a local file has an unsupported extension or a local directory contains no
            recognizable dataset files.
    """
    if supported_datasets is None or dataset_combos is None:
        from modelopt.torch.utils.dataset_utils import DATASET_COMBOS, SUPPORTED_DATASET_CONFIG

        if supported_datasets is None:
            supported_datasets = SUPPORTED_DATASET_CONFIG
        if dataset_combos is None:
            dataset_combos = DATASET_COMBOS

    expanded = os.path.expanduser(dataset_path_or_name)
    candidate = Path(expanded)

    if candidate.is_file():
        builder = _file_builder_for_path(candidate)
        if builder is None:
            raise ValueError(
                f"Unsupported calibration file extension for '{dataset_path_or_name}'. "
                f"Supported extensions: {sorted(_FILE_EXT_TO_BUILDER)} and {_COMPRESSED_JSONL_SUFFIXES}."
            )
        return ResolvedCalibrationSource(
            kind="local_file",
            original=dataset_path_or_name,
            path=candidate,
            builder=builder,
            data_files=[str(candidate)],
        )

    if candidate.is_dir():
        if any((candidate / marker).is_file() for marker in _ARROW_DISK_MARKERS):
            return ResolvedCalibrationSource(
                kind="local_arrow",
                original=dataset_path_or_name,
                path=candidate,
            )

        mirror_key = _match_registered_mirror(candidate, supported_datasets)
        if mirror_key is not None:
            return ResolvedCalibrationSource(
                kind="local_mirror",
                original=dataset_path_or_name,
                path=candidate,
                registered_key=mirror_key,
            )

        builder, data_files = _collect_dir_data_files(candidate)
        if data_files:
            return ResolvedCalibrationSource(
                kind="local_dir",
                original=dataset_path_or_name,
                path=candidate,
                builder=builder,
                data_files=data_files,
            )

        raise ValueError(
            f"Local calibration directory '{dataset_path_or_name}' contains no Arrow "
            f"save_to_disk metadata ({_ARROW_DISK_MARKERS}) and no supported data files "
            f"({sorted(_FILE_EXT_TO_BUILDER)})."
        )

    # Path does not exist on disk: fail fast if it clearly looks like a local filesystem path.
    if _looks_like_local_path(dataset_path_or_name):
        raise FileNotFoundError(
            f"Calibration dataset path does not exist: '{dataset_path_or_name}'"
        )

    # Check combos (optionally remapping members to local_root for offline clusters).
    if dataset_path_or_name in dataset_combos:
        members: list[str] = []
        root_path = Path(os.path.expanduser(str(local_root))) if local_root else None
        for member in dataset_combos[dataset_path_or_name]:
            remapped = member
            if root_path is not None and member in supported_datasets:
                hf_path = supported_datasets[member].get("config", {}).get("path")
                if hf_path and (root_path / hf_path).is_dir():
                    remapped = str(root_path / hf_path)
            members.append(remapped)
        return ResolvedCalibrationSource(
            kind="combo",
            original=dataset_path_or_name,
            combo_members=members,
        )

    # Case-insensitive lookup in SUPPORTED_DATASET_CONFIG.
    lower_lookup = {k.lower(): k for k in supported_datasets}
    if dataset_path_or_name.lower() in lower_lookup:
        return ResolvedCalibrationSource(
            kind="registered",
            original=dataset_path_or_name,
            registered_key=lower_lookup[dataset_path_or_name.lower()],
        )

    return ResolvedCalibrationSource(kind="hf_hub", original=dataset_path_or_name)


def _extract_text_from_sample(sample: Any, tokenizer: Any, apply_chat_template: bool = True) -> str:
    """Extract plain text from common dataset schemas (text, messages, conversations, prompt)."""
    if isinstance(sample, list) and sample and isinstance(sample[0], dict):
        messages = _normalize_conversations(sample)
        return _format_messages(messages, tokenizer, apply_chat_template)

    if not isinstance(sample, dict):
        return str(sample)

    for chat_key in ("messages", "conversations"):
        if chat_key in sample and isinstance(sample[chat_key], list) and sample[chat_key]:
            messages = _normalize_conversations(sample[chat_key])
            return _format_messages(messages, tokenizer, apply_chat_template, tools=sample.get("tools"))

    for text_key in ("text", "article", "content", "prompt", "input"):
        val = sample.get(text_key)
        if isinstance(val, str) and val.strip():
            return val

    raise ValueError(
        f"Could not auto-detect text field from calibration sample keys: {sorted(sample.keys())}"
    )


def _normalize_conversations(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize ShareGPT (from/value) or OpenAI (role/content) turns to role/content dicts."""
    role_map = {"human": "user", "gpt": "assistant", "system": "system"}
    normalized = []
    for turn in turns:
        if "role" in turn and "content" in turn:
            normalized.append(turn)
        elif "from" in turn and "value" in turn:
            role = role_map.get(turn["from"], turn["from"])
            normalized.append({"role": role, "content": turn["value"]})
        else:
            raise ValueError(f"Unsupported conversation turn format: {turn!r}")
    return normalized


def _format_messages(
    messages: list[dict[str, Any]],
    tokenizer: Any,
    apply_chat_template: bool,
    tools: Any | None = None,
) -> str:
    if apply_chat_template and getattr(tokenizer, "chat_template", None):
        kwargs: dict[str, Any] = {"tokenize": False}
        if tools is not None:
            kwargs["tools"] = tools
        return tokenizer.apply_chat_template(messages, **kwargs)
    return "\n".join(f"{m['role']}: {m['content']}" for m in messages)


def _read_jsonl_files_fallback(
    files: list[str],
    num_samples: int,
    tokenizer: Any,
    apply_chat_template: bool,
) -> list[str]:
    """Line-by-line JSONL reader used when Arrow schema inference fails on heterogeneous JSONL."""
    texts: list[str] = []
    for file_path in files:
        with open(file_path, encoding="utf-8") as f:
            for line_idx, line in enumerate(f):
                if len(texts) >= num_samples:
                    return texts
                if not line.strip():
                    continue
                sample = json.loads(line)
                try:
                    text = _extract_text_from_sample(sample, tokenizer, apply_chat_template)
                except ValueError as exc:
                    warnings.warn(f"Skipping {file_path}:{line_idx + 1}: {exc}")
                    continue
                if text:
                    texts.append(text)
    return texts


def _slice_random_offset(
    texts: list[str],
    max_sequence_length: int,
    seed: int = 0,
) -> list[str]:
    """Apply deterministic random character-offset slicing for long documents."""
    rng = random.Random(seed)
    max_chars = int(max_sequence_length / 0.75)
    sliced: list[str] = []
    for full_text in texts:
        if len(full_text) > max_chars:
            start = rng.randint(0, len(full_text) - max_chars)
            sliced.append(full_text[start : start + max_chars])
        else:
            sliced.append(full_text)
    return sliced


def load_local_calibration_texts(
    source: ResolvedCalibrationSource,
    *,
    num_samples: int,
    tokenizer: Any,
    apply_chat_template: bool = True,
    dataset_config: str | None = None,
    split: str | None = None,
) -> list[str]:
    """Load raw text samples for a resolved local file, Arrow dir, mirror, or shard directory."""
    from datasets import load_dataset, load_from_disk
    from modelopt.torch.utils.dataset_utils import SUPPORTED_DATASET_CONFIG

    if source.kind == "local_arrow":
        assert source.path is not None
        ds = load_from_disk(str(source.path))
        if hasattr(ds, "keys"):
            chosen_split = split or ("train" if "train" in ds else next(iter(ds.keys())))
            ds = ds[chosen_split]
        texts: list[str] = []
        for sample in ds:
            if len(texts) >= num_samples:
                break
            text = _extract_text_from_sample(sample, tokenizer, apply_chat_template)
            if text:
                texts.append(text)
        return texts

    if source.kind == "local_mirror":
        assert source.path is not None and source.registered_key is not None
        entry = SUPPORTED_DATASET_CONFIG[source.registered_key]
        cfg = entry["config"].copy()
        cfg["path"] = str(source.path)
        if dataset_config is not None:
            cfg["name"] = dataset_config
        elif "name" in cfg and not (source.path / str(cfg["name"])).is_dir():
            # Flattened local mirror without the HF config subdirectory.
            cfg.pop("name")

        raw_splits = [split] if split is not None else cfg.pop("split", ["train"])
        if split is not None:
            cfg.pop("split", None)
        splits = raw_splits if isinstance(raw_splits, list) else [raw_splits]

        data_files_tmpl = entry.get("data_files")
        num_per_split = [num_samples // len(splits)] * len(splits)
        num_per_split[-1] += num_samples - sum(num_per_split)

        texts = []
        for split_name, quota in zip(splits, num_per_split):
            if quota <= 0:
                continue
            if data_files_tmpl and list(source.path.glob(data_files_tmpl.format(split=split_name))):
                ds = load_dataset(
                    "json",
                    data_files=str(source.path / data_files_tmpl.format(split=split_name)),
                    split="train",
                    streaming=True,
                )
            else:
                ds = load_dataset(streaming=True, split=split_name, **cfg)
            for idx, sample in enumerate(ds):
                if idx >= quota:
                    break
                if apply_chat_template and "chat_key" in entry and getattr(tokenizer, "chat_template", None):
                    text = _format_messages(
                        _normalize_conversations(sample[entry["chat_key"]]),
                        tokenizer,
                        apply_chat_template=True,
                        tools=sample.get("tools"),
                    )
                else:
                    text = entry["preprocess"](sample)
                if text:
                    texts.append(text)
        return texts

    # local_file or local_dir
    assert source.builder is not None and source.data_files
    try:
        ds = load_dataset(
            source.builder,
            data_files=source.data_files,
            split=split or "train",
            streaming=True,
        )
        texts = []
        for sample in ds:
            if len(texts) >= num_samples:
                break
            text = _extract_text_from_sample(sample, tokenizer, apply_chat_template)
            if text:
                texts.append(text)
        return texts
    except Exception as exc:
        if source.builder == "json" and all(f.lower().endswith(".jsonl") for f in source.data_files):
            warnings.warn(
                f"Falling back to line-by-line JSONL reader for '{source.original}' "
                f"after HF datasets error: {type(exc).__name__}: {exc}"
            )
            return _read_jsonl_files_fallback(
                source.data_files, num_samples, tokenizer, apply_chat_template
            )
        raise


def _pack_texts_into_tensor(
    texts: list[str],
    tokenizer: Any,
    num_samples: int,
    seq_length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack texts into an EOS-separated token stream sliced into fixed-length rows."""
    sep_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.pad_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else sep_id
    if pad_id is None:
        pad_id = 0

    token_stream: list[int] = []
    target_tokens = num_samples * seq_length
    for text in texts:
        token_stream.extend(tokenizer.encode(text, add_special_tokens=False))
        if sep_id is not None:
            token_stream.append(sep_id)
        if len(token_stream) >= target_tokens:
            break

    if not token_stream:
        return (
            torch.empty((0, seq_length), dtype=torch.long),
            torch.empty((0, seq_length), dtype=torch.long),
        )

    rows_ids: list[list[int]] = []
    rows_mask: list[list[int]] = []
    for start in range(0, min(len(token_stream), target_tokens), seq_length):
        chunk = token_stream[start : start + seq_length]
        valid = len(chunk)
        if valid < seq_length:
            chunk = chunk + [pad_id] * (seq_length - valid)
            mask = [1] * valid + [0] * (seq_length - valid)
        else:
            mask = [1] * seq_length
        rows_ids.append(chunk)
        rows_mask.append(mask)
        if len(rows_ids) >= num_samples:
            break

    return torch.tensor(rows_ids, dtype=torch.long), torch.tensor(rows_mask, dtype=torch.long)


class _DictTensorDataset(torch.utils.data.Dataset):
    def __init__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, device: str | torch.device):
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.device = device

    def __len__(self) -> int:
        return self.input_ids.shape[0]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self.input_ids[idx].to(self.device),
            "attention_mask": self.attention_mask[idx].to(self.device),
        }


def build_calibration_dataloader(
    dataset_path_or_name: str,
    tokenizer: Any,
    *,
    num_samples: int = 512,
    seq_length: int = 4096,
    batch_size: int = 1,
    pack: bool = True,
    use_random_offset: bool = False,
    apply_chat_template: bool = True,
    dataset_config: str | None = None,
    split: str | None = None,
    local_root: str | Path | None = None,
    device: str | torch.device = "cuda",
) -> DataLoader:
    """Build a DP-sharded calibration DataLoader for Megatron-Core models.

    Ensures left-padding and a valid ``pad_token`` on a deepcopy of ``tokenizer`` before
    tokenization, resolves local paths deterministically, and delegates Hub/registered datasets
    to ModelOpt's shared Megatron calibration dataloader when appropriate.
    """
    from megatron.core import parallel_state as mpu

    tok = copy.deepcopy(tokenizer)
    if getattr(tok, "pad_token", None) is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    source = resolve_calibration_source(
        dataset_path_or_name,
        local_root=local_root or os.environ.get("HF_LOCAL_DATASET_ROOT"),
    )

    dp_size = mpu.get_data_parallel_world_size() if mpu.is_initialized() else 1
    dp_rank = mpu.get_data_parallel_rank() if mpu.is_initialized() else 0

    # Delegate registered/HF Hub/combo sources to ModelOpt's shared loader when no local-only
    # overrides (random offset, custom dataset_config, custom split) are requested.
    if (
        source.kind in ("registered", "hf_hub", "combo")
        and not use_random_offset
        and dataset_config is None
        and split is None
    ):
        from modelopt.torch.utils.plugins.megatron_calibration import (
            get_megatron_calibration_dataloader,
        )

        if source.kind == "combo":
            assert source.combo_members is not None
            per_member = [num_samples // len(source.combo_members)] * len(source.combo_members)
            per_member[-1] += num_samples - sum(per_member)
            # If any combo member was remapped to a local path, load locally to honor our resolver.
            if any(Path(m).exists() for m in source.combo_members):
                texts: list[str] = []
                for member, quota in zip(source.combo_members, per_member):
                    sub_source = resolve_calibration_source(member)
                    fetch_n = quota * 4 if pack else quota
                    if sub_source.kind in ("local_file", "local_arrow", "local_mirror", "local_dir"):
                        texts.extend(
                            load_local_calibration_texts(
                                sub_source,
                                num_samples=fetch_n,
                                tokenizer=tok,
                                apply_chat_template=apply_chat_template,
                            )
                        )
                    else:
                        from modelopt.torch.utils.dataset_utils import get_dataset_samples

                        texts.extend(
                            get_dataset_samples(
                                sub_source.registered_key or sub_source.original,
                                num_samples=fetch_n,
                                apply_chat_template=apply_chat_template,
                                tokenizer=tok,
                            )
                        )
                random.Random(0).shuffle(texts)
                return _texts_to_dataloader(
                    texts, tok, num_samples, seq_length, batch_size, pack, dp_size, dp_rank, device
                )
            return get_megatron_calibration_dataloader(
                tok,
                dataset_name=source.original,
                batch_size=batch_size,
                num_samples=num_samples,
                seq_length=seq_length,
                device=device,
                apply_chat_template=apply_chat_template,
                pack=pack,
            )

        return get_megatron_calibration_dataloader(
            tok,
            dataset_name=source.registered_key or source.original,
            batch_size=batch_size,
            num_samples=num_samples,
            seq_length=seq_length,
            device=device,
            apply_chat_template=apply_chat_template,
            pack=pack,
        )

    # Local sources (file / Arrow dir / mirror / shard dir) or Hub sources with explicit overrides.
    fetch_samples = num_samples * 4 if pack else num_samples
    if source.kind in ("local_file", "local_arrow", "local_mirror", "local_dir"):
        texts = load_local_calibration_texts(
            source,
            num_samples=fetch_samples,
            tokenizer=tok,
            apply_chat_template=apply_chat_template,
            dataset_config=dataset_config,
            split=split,
        )
    else:
        from modelopt.torch.utils.dataset_utils import get_dataset_samples

        target = source.registered_key or source.original
        texts = get_dataset_samples(
            target,
            num_samples=fetch_samples,
            apply_chat_template=apply_chat_template,
            tokenizer=tok,
            split=split,
        )

    if use_random_offset:
        texts = _slice_random_offset(texts, seq_length)

    return _texts_to_dataloader(
        texts, tok, num_samples, seq_length, batch_size, pack, dp_size, dp_rank, device
    )


def _texts_to_dataloader(
    texts: list[str],
    tokenizer: Any,
    num_samples: int,
    seq_length: int,
    batch_size: int,
    pack: bool,
    dp_size: int,
    dp_rank: int,
    device: str | torch.device,
) -> DataLoader:
    if pack:
        input_ids, attention_mask = _pack_texts_into_tensor(texts, tokenizer, num_samples, seq_length)
    else:
        encoded = tokenizer(
            texts[:num_samples],
            return_tensors="pt",
            padding="max_length",
            max_length=seq_length,
            truncation=True,
        )
        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]

    dataset = _DictTensorDataset(input_ids, attention_mask, device=device)
    sampler = (
        DistributedSampler(dataset, num_replicas=dp_size, rank=dp_rank, shuffle=False)
        if dp_size > 1
        else None
    )
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, shuffle=False)
