# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""DiT raw-data adapters for native Megatron sampling and data loading.

The source reader exposes physical cache rows. These map-style adapters expose
logical training indices, leaving DP sharding and consumed-sample offsets to the
native single sampler. Flow-noise seeds follow logical indices; raw ultraVideo
rows are shuffled once per epoch with a private CPU generator.
"""

from functools import lru_cache, partial

import torch
from torch.utils.data.datapipes.map import SequenceWrapper

from megatron.core.datasets.ultra_video_dataset import UltraVideoDataset
from megatron.core.datasets.utils import Split


@lru_cache(maxsize=2)
def _epoch_shuffle(length, seed, epoch):
    """Cache CPU permutations without changing the model's global RNG state."""
    generator = torch.Generator(device="cpu").manual_seed((seed + epoch) % (2**63 - 1))
    return torch.randperm(length, generator=generator, device="cpu")


def _load_ultra_video_sample(index, *, source, seed):
    """Map the native sampler's global logical index to a cache row and flow seed."""
    epoch, offset = divmod(index, len(source))
    physical_index = int(_epoch_shuffle(len(source), seed, epoch)[offset])
    sample = source[physical_index]
    sample_seed = (seed + index) % (2**63 - 1)
    return dict(sample, _seed=sample_seed)


def build_dit_dataset(data_config, num_samples, seed=1234, split=None, cache_profile=None):
    """Connect real cached samples to the native sampler's logical indices."""
    if num_samples < 0:
        raise ValueError("num_samples must be nonnegative")
    data_config.validate()
    if split not in (None, Split.train):
        raise ValueError("Cached DiT data supports training only")
    source = UltraVideoDataset(data_config.path, cache_profile=cache_profile)
    load_sample = partial(_load_ultra_video_sample, source=source, seed=seed)
    dataset = SequenceWrapper(range(num_samples)).map(load_sample)
    dataset.split = split
    dataset.source_dataset = source
    return dataset


def build_dit_datasets(train_val_test_num_samples, vp_stage=None):
    """Use every selected real clip for training, without an automatic holdout."""
    if vp_stage is not None:
        raise ValueError("DiT has no virtual pipeline stages")
    from megatron.training.global_vars import get_run_config
    from megatron.training.utils import print_rank_0

    cfg = get_run_config()
    if cfg.validation.full_validation or any(count is None for count in train_val_test_num_samples):
        raise ValueError("DiT does not support full validation; set eval_iters to 0")
    data = cfg.data
    data.validate()
    if any(train_val_test_num_samples[1:]):
        raise ValueError("Cached DiT data supports training only; set eval_iters to 0")
    count = train_val_test_num_samples[0]
    if not count:
        return None, None, None
    dataset = build_dit_dataset(
        data,
        int(count),
        seed=cfg.rng.seed,
        split=Split.train,
        cache_profile=cfg.model.spec_metadata().get("cache_profile"),
    )
    print_rank_0(
        f"ultraVideo train: {len(dataset.source_dataset)} real clips, {count} logical samples"
    )
    return dataset, None, None
