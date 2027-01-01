{/*
   Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
   NVIDIA CORPORATION and its licensors retain all intellectual property
   and proprietary rights in and to this software, related documentation
   and any modifications thereto. Any use, reproduction, disclosure or
   distribution of this software and related documentation without an express
   license agreement from NVIDIA CORPORATION is strictly prohibited.
*/}

# Offline Logits Knowledge Distillation

Teachers write [Offline KD V3](offline_logits_distillation_v3.md) caches, which store
the training inputs beside the targets and replace the student's training dataloader.
Students read V3 by default. This page describes the shared run configuration and
reading existing V1/V2 caches, selected with `--logits-load-format 2` (or
`student_load.format: 2`); the legacy reader detects V1 shards itself.

Offline logits knowledge distillation (KD) trains a student model against a teacher's
cached top-K token log-probabilities instead of running the teacher live. A separate
teacher run saves top-K log-probs to disk once; any number of later student runs stream
them back and add a forward-KL loss term, without ever loading teacher weights. This
decouples teacher and student compute (different job, different cluster, different
time) and removes the teacher's memory/compute footprint from the student job entirely.

This is a different mechanism from [ModelOpt's knowledge distillation](https://github.com/NVIDIA/Megatron-LM/blob/dev/examples/post_training/modelopt/distillation.md),
which runs teacher and student together in the same process via module-swap. Use offline
logits KD when the teacher is too large/expensive to co-locate with the student, or when
you want to distill from the same cached teacher run into several independent student
configurations.

Implemented in [`megatron/training/distillation/`](https://github.com/NVIDIA/Megatron-LM/tree/dev/megatron/training/distillation):
- `logits_saver.py` — `LogitsSaverHooks`, the teacher's top-K extraction, extended by the
  V3 saver.
- `cached_logits_loss.py` — `LossFuncCallable` (student-side loss), `CachedLogitsKDLoss`,
  `StudentLogitsCapture`.
- `utils.py` — shared tar/storage format, index bit-packing, and the DP/MBS/GBS
  resharding plan.

## Run Configuration

Offline KD is configured on `PretrainConfigContainer.offline_distillation`, independently
of the online ModelOpt `distillation` section. Omit it (or set it to `null`) to disable
offline KD. When present, **exactly one** of `teacher_save` or `student_load` must be set;
an empty section or a run that both saves and loads logits is rejected before runtime
initialization. `student_load` also cannot be combined with online `distillation`.

The following are sections of a teacher run config:

```yaml
train:
  _target_: megatron.training.config.training_config.TrainingConfig
  # Other training settings omitted.
  freeze_all_layers: true
checkpoint:
  _target_: megatron.training.config.training_config.CheckpointConfig
  # The checkpoint output directory and save interval also determine when logits flush.
  save: /teacher-dump-progress
  save_interval: 100
  async_save: true
  use_persistent_ckpt_worker: true
offline_distillation:
  _target_: megatron.training.config.offline_distillation_config.OfflineDistillationConfig
  teacher_save:
    _target_: megatron.training.config.offline_distillation_config.LogitsSaveConfig
    directory: /teacher-cache
    top_k: 128
    top_p: null
    min_k: 1
    dtype: fp16
```

A student run reading a legacy V1/V2 cache instead uses:

```yaml
offline_distillation:
  _target_: megatron.training.config.offline_distillation_config.OfflineDistillationConfig
  student_load:
    _target_: megatron.training.config.offline_distillation_config.LogitsLoadConfig
    directory: /teacher-cache
    format: 2
    loss_alpha: 1.0
    decode_threads: 4
    msc_prefetch_depth: 2
    ignore_errors: false
    ignore_hash: false
```

Batch sizes stay in `train`, dataset and packing settings in `data`, and progress in
`TrainState`; these are not duplicated in the offline KD config. Both phases require a
fixed global batch size (no ramp-up, step batch-size schedule or
`decrease_batch_size_if_needed`) and a configured `data.dataset`; `teacher_save` also
requires `checkpoint.save`, since logits flush with checkpoint saves. Freezing is an independent training setting: `teacher_save` can also
capture logits during active training when `train.freeze_all_layers` is false.
Frozen runs disable distributed-optimizer and parameter-gather overlap flags before
checking their prerequisites, so a teacher dump can reuse those settings from a
training recipe. Validation checks a temporary copy; finalization updates the run
config and warns about settings it disables, and about a `teacher_save` run whose layers
are not frozen.

The existing `--logits-save-*`, `--logits-load-*`, and `--freeze-all-layers` CLI flags
remain supported. They populate these config sections once; the saver, reader, and loss
then use the active run config rather than the CLI namespace. Dataset hashes and the
legacy on-disk format are unchanged, so existing v1 and v2 teacher caches remain readable.

### Native Python recipe launch

A recipe declares the text forward step, `llm_step`, in `cfg.forward_step`, as any text
recipe does; `megatron.training.api.pretrain` replaces it with the offline KD forward step
for text GPT/Hybrid models. No legacy argument namespace or custom forward step is
required. Save this shared base as `offline_kd_recipes.py` at the
repository root; the [V3 recipes](offline_logits_distillation_v3.md#native-python-recipes)
add a teacher and student that dump and replay a cache with mock data and randomly
initialized weights (a pipeline smoke run, not a useful distilled model):

```python
from megatron.bridge.models.transformer_config import TransformerConfig
from megatron.bridge.recipes.common import _pretrain_common
from megatron.training.config import (
    LogitsLoadConfig,
    LogitsSaveConfig,
    OfflineDistillationConfig,
    TokenizerConfig,
)
from megatron.training.models import GPTModelConfig


def _base(progress):
    cfg = _pretrain_common()
    cfg.model = GPTModelConfig(
        transformer=TransformerConfig(
            num_layers=2,
            hidden_size=128,
            num_attention_heads=4,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            max_seq_length_per_sample=128,
        ),
        seq_length=128,
        vocab_size=128,
    )
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    cfg.tokenizer = TokenizerConfig(tokenizer_type="NullTokenizer", vocab_size=128)
    cfg.data.dataset.sequence_length = 128
    cfg.train.train_iters = 8
    cfg.train.global_batch_size = 8
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_iters = 0
    cfg.validation.eval_interval = None
    cfg.scheduler.lr_warmup_iters = 0
    cfg.checkpoint.load = None
    cfg.checkpoint.save = progress
    cfg.checkpoint.save_interval = 2
    cfg.checkpoint.async_save = True
    cfg.checkpoint.use_persistent_ckpt_worker = True
    cfg.logger.tensorboard_dir = None
    return cfg


def student_v2():
    """Train against an existing V1/V2 cache."""
    cfg = _base("/tmp/offline-kd/student-progress")
    cfg.offline_distillation = OfflineDistillationConfig(
        student_load=LogitsLoadConfig(directory="/data/v2-cache", format=2)
    )
    return cfg
```

For real runs, replace the model and tokenizer together. A legacy student reconstructs
its training inputs from `cfg.data`, so the dataset's construction, order, masks and
packing must stay aligned with the teacher run that wrote the cache. Ordinary
validation uses the validation dataset and LM loss, independently of cached KD targets.
Keep teacher and student progress directories separate; use fresh paths for a new run.
`--dry-run` validates a recipe without launching training. Existing text forward-step
callables supplied explicitly to the native API are also adapted for offline KD;
custom steps remain responsible for their own KD integration.


## How It Works

**Saving (teacher run):** pass `--logits-save-dir`; the teacher writes a
[V3 cache](offline_logits_distillation_v3.md#dumping). `LogitsSaverHooks` attaches a
forward hook to the model's output layer on the last pipeline stage
(`megatron/training/training.py`, gated on `offline_distillation.teacher_save`). Each
microbatch's logits are converted to top-K log-probs (TP-aware: local top-K is computed
per rank first, then gathered to TP rank 0 for the global top-K, avoiding a
full-vocab-sized tensor), optionally narrowed further with top-P nucleus masking. A
dedicated teacher-dump run should also pass `--freeze-all-layers`; without it, the model
keeps training (LM loss computed, gradients applied) while logits are saved on the side.

**Loading (student run):** pass `--logits-load-dir` and `--logits-load-format 2`.
`StudentLogitsCapture` attaches a
capture hook to the student's output layer; `LossFuncCallable` (built once per process
by `build_loss_func` in `megatron/training/losses.py`, which the entry points inject into
`forward_step` as the loss callback; it reuses its reader across microbatches) streams the
matching tar shard(s) for the current DP rank and training iteration via a
`torch.utils.data.DataLoader` (`pin_memory=True`, decode overlapped with GPU compute),
and computes the sparse forward KL divergence `KL(teacher ‖ student)` between the
teacher's top-K positions and the student's log-probs at those same vocab indices. The
total loss is `alpha * kd_loss + (1 - alpha) * lm_loss`.

Both hooks are attached automatically based on the config sections or CLI flags below — no application
code changes are needed beyond invoking `pretrain_gpt.py` / `pretrain_hybrid.py` with
the relevant `--logits-save-*` or `--logits-load-*` flags.

## Legacy On-Disk Format

V1/V2 shards are named `dp{D}__{start}-{end}.tar`, keyed by the **global sample index range**
`[start, end)` they cover (not by iteration number), so shard identity is independent of
global batch size. Each tar's first member is a JSON metadata blob (`_meta.json`,
including a dataset-identity hash used to catch teacher/student data mismatches) followed
by one compressed payload per saved iteration. Vocab indices are stored as 16 low bits
(`uint16`) plus a separately bit-packed 17th bit (1 bit/element via
`numpy.packbits`/`unpackbits`, not `torch.bool`'s 1 byte/element), reconstructed as
`(bit_17 << 16) | low_16_bits`.

Superseded shards from a crash-and-resume are quarantined (renamed with a `.stale`
suffix, not deleted) rather than overwritten in place, so a crash mid-write never leaves
two overlapping live shards for the same range.

## Resharding

The student run's parallelism does not need to match the teacher run's:

- **Data parallelism** may differ freely between save and load, including non-power-of-2
  ratios (e.g. 6 saved DP ranks → 4 loaded DP ranks).
- **Micro-batch size** and **global batch size** may each differ from the teacher run,
  provided the new value is an integer multiple (in either direction) of the saved
  value.
- **Context parallelism:** shards store complete sample rows. Dense sequences use the
  configured global boundary layout. Static packed SFT and ordinary inter-document
  masking use the current Core producer's token indices at loss time, including any
  padding Core adds for CP/SP; document partitioning is not reconstructed by the reader.
  Legacy SFT caches retain their original physical padding: changing the student CP
  size remains subject to the saved-padding compatibility checks, and packed rows
  cannot be shortened. Ordinary IDM normalization still applies at CP size one.

Packed loading buffers complete targets until the current microbatch's producer map
is available. At CP size `C`, those retained buffers can be about `C` times larger than
pre-sliced buffers. Selection copies only the current CP rank's rows into pinned CPU
staging when the source is pinned; it does not transpose/copy the entire target buffer.
The on-disk V1/V2 encodings and sample identities are unchanged.

A `LogprobsReshardPlan` (`megatron/training/distillation/legacy/utils.py`) computes, for each
load-side microbatch, which saved DP-rank shard(s) and row ranges to read.

## Related Arguments

**Teacher saving:**

| Argument | Description |
| --- | --- |
| `--logits-save-dir` | Directory (local path or `msc://` object-store URL) to write a V3 cache to. Requires `--save`, `--save-interval` (the flush interval), `--async-save` and `--use-persistent-ckpt-worker`; see [V3 dumping](offline_logits_distillation_v3.md#dumping) for the remaining requirements. |
| `--logits-save-top-k` | Number of top log-probs to save per token. Default: `128`. |
| `--logits-save-top-p` | Optional top-P (nucleus) threshold applied after top-K selection — keeps only the smallest prefix of entries whose cumulative probability mass reaches this value. Must be in `(0, 1]`. Default: `None` (disabled). |
| `--logits-save-top-p-min-k` | Minimum entries kept per token when top-P masking is active, regardless of cumulative mass. Default: `1`. |
| `--logits-save-dtype` | On-disk dtype for saved log-probabilities: `fp16` or `fp32`. Default: `fp16`. |
| `--freeze-all-layers` | Freezes all model parameters. Not required by `--logits-save-dir`, but recommended for a dedicated teacher-dump run: without it, the LM loss is still computed and gradients still update the model while logits are being saved. |

**Student loading:**

| Argument | Description |
| --- | --- |
| `--logits-load-dir` | Directory to load cached teacher top-K log-probs from. |
| `--logits-load-format` | Cache format: `3` (default) replays a V3 cache; `1` or `2` read a legacy cache beside the ordinary training dataset. |
| `--logits-load-decode-threads` | Number of threads used to parallelize zstd decompression and `torch.load` inside the DataLoader. Default: `4`. |
| `--logits-load-msc-prefetch-depth` | For remote (MSC/object-store) shards, how many whole tar shards to prefetch ahead of sequential consumption. Default: `2`. |
| `--logits-load-kd-loss-alpha` | Weight `alpha` in `alpha * kd_loss + (1 - alpha) * lm_loss`. Default: `1.0`. |
| `--logits-load-ignore-errors` | If set, KD loss errors are logged as warnings and training falls back to LM-only loss instead of crashing. |
| `--logits-load-ignore-hash` | If set, skips the dataset-identity hash check on loaded shards. Use only when intentionally loading logits saved under a different (but known-compatible) dataset configuration. |

## Assumptions and Restrictions

- The student run must use the **same dataset seed (`data.dataset.random_seed`) and data
  pipeline** as the teacher run that produced the cached log-probs, so the global sample
  ordering matches.
- Teacher data must be saved with payload `format_version >= 2` for full DP/MBS/GBS
  resharding support. Older `format_version == 1` shards are still readable but are
  restricted to DP-only resharding, via a legacy reader slated for removal once existing
  caches are regenerated.
- The loader enforces sequential, non-overlapping shard consumption per saved DP rank,
  and checks every iteration that the cached teacher data starts at the same global
  sample as the student's batch (`consumed_train_samples`). Teacher data that is behind
  (duplicate/overlapping shards) is skipped with a warning; teacher data that is ahead
  (missing shards, or a global batch size that changes mid-run such as
  `--rampup-batch-size`) raises a clear error instead of training on misaligned targets.
  These checks verify sample positions, not token contents.
- If the teacher's saved sequence length is longer than the student's, the loader trims
  the teacher tensors to match; the reverse (teacher shorter than student) is not
  currently handled.
- PP > 1 support relies on a per-pipeline-stage collective for remote shard discovery
  (all last-PP-stage ranks participate) rather than a world-group broadcast, to avoid
  deadlocking with the loader's restriction to the last pipeline stage.
