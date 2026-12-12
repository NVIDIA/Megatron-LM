# Triton autotune configuration policy

Independent timing-based autotuning can choose different tilings on different
ranks or cold runs. Those tilings can change floating-point reduction order.
Pinning chooses a configuration without benchmarking; it does not establish
determinism inside the kernel or across the whole training job.

## Configure through training arguments or Python

`AutotunePolicy` is an immutable configuration object. It holds user-supplied
settings such as selection mode, module scope, table paths, and verification
cadence. Installing it applies the settings to the whole process, so it is
installed once, during initialization, before any Triton kernel runs.

`initialize_megatron` builds the policy from the `--triton-autotune-*`
arguments and installs it right after enabling batch-invariant mode, before
distributed initialization, so the kernel warm-up before model construction
already runs under it. `--deterministic-mode` selects
`pinned` for a policy that leaves `mode` unset. `--yaml-cfg` users put the policy
in a top-level `triton_autotune` section:

```yaml
triton_autotune:
  table_path: ["/path/to/tables"]
  on_miss: error
  verify_every: 10
  verify_strict: true
```

Autotune CLI arguments cannot be combined with `--yaml-cfg`; put the options in
the YAML section instead.

Applications that build models without Megatron's training initializer call
`install` themselves before launching kernels:

```python
from megatron.core.tuning import AutotunePolicy, install

install(
    AutotunePolicy(table_path=("/path/to/tables",), on_miss="error", verify_every=10),
    deterministic=True,
)
```

`install` replaces the previous policy, and `install()` restores the default. A
mapping is converted to `AutotunePolicy` and any other type is rejected first.
`install` raises if the policy cannot be carried out, such as when its recording
path is not writable or when Triton is installed without the
`triton.runtime.autotuner.Autotuner` that the adapter patches, and the previous
policy then stays in place. Without Triton no kernel is autotuned, so there is
nothing to patch. Installation does not query CUDA, and
architecture tables load on the first pinned kernel invocation. Changing the
policy clears selected configurations, tables, and diagnostics. The adapter does
not add thread-safety to Triton's mutable state.

Installation resolves an omitted mode into a separate policy value and never
modifies the supplied `AutotunePolicy`. The runtime adapter in `interception.py`
owns loaded tables, selected-config caches, recorded winners, and diagnostics.
For example, `table_path` specifies where to read a table; the table's entries
are loaded into runtime state when a pinned kernel first executes.

## Selection and scope

On the first pinned invocation for an autotuner, architecture, and tuning key,
the adapter applies the kernel's pruning rules and selects from the remaining
live candidates:

1. A matching architecture-table entry.
2. A matching `block_sizes` configuration override.
3. The lowest static-cost candidate, or an error when `on_miss="error"`.

The adapter temporarily supplies a singleton candidate list to the original
`Autotuner.run`, then restores the list and argument state, even after failure.
This skips timing and Triton's tuning-cache lookup, including versions that
benchmark a singleton returned by `early_config_prune`. Live config hooks are
preserved.

After a successful launch, the selected config is cached per autotuner, GPU
architecture, and tuning key (including tensor dtypes). Repeated calls skip
pruning and selection; launch hooks still run every time. Inputs that affect
pruning must be represented in the kernel's tuning key. Changing `block_sizes`
requires installing a new policy, which invalidates cached selections.

The static fallback is reproducible for identical candidates and inputs. Its
cost estimate ranks candidates by tile size times pipeline stages, which shared
memory grows with. Tile sizes are the integer arguments named `BLOCK*` or, as
flash-linear-attention and the kernels forked from it name them, `B` plus the
tiled dimension (`BT`, `BK`, `BV`, `BS`, ...). Among equal tile costs it prefers
one warpgroup (4 warps), the smallest launch on which Triton uses Hopper's and
Blackwell's warpgroup tensor-core instructions, then the nearest larger warp
count, then the nearest smaller one. The estimate is not a throughput model and cannot predict every
compile-time resource failure. Invalid selections raise; they never retry with
timing.

By default the adapter covers `mamba_ssm`, `transformer_engine`,
`megatron.core`, `cudnn` (the cuTile kernels below), and `fla`
(flash-linear-attention), including submodules, so
every in-tree Triton autotuner (SSM ops and fusions such as the MLA RoPE and mHC
kernels) is covered, including those imported before model configuration, and so
are the FLA kernels that KDA and Gated Delta Product layers run. Override
`modules` to include another package; this replaces the default list.

FLA also dispatches some backward kernels to TileLang when TileLang is
installed. Those never reach Triton's autotuner, and need no pinning: their tile
sizes, warps and stages are fixed by the input shapes and the GPU, not timed.
The kernel determinism tests replay KDA and GDP through them.

Some covered kernels produce the same values whatever configuration they run.
`config_invariant` lists them by qualified name (`module.function`); they keep
Triton's timed choice under pinning, since pinning would only cost throughput,
and their choices are not logged or compared. By default it lists only pure data
movement, Transformer Engine's MoE permutation kernels: even elementwise
arithmetic can round differently between configurations, because the layout
decides whether values are computed packed or promoted and whether multiplies
and adds are fused. A GPU test forces every candidate of each default entry and
checks for bit-identical outputs. A pinned kernel without a table entry falls
back to the cheapest candidate, which can be several times slower than the
fastest one. The packaged `sm100` and `sm103` tables carry entries for the
in-tree MLA RoPE and mHC kernels; on other architectures, record a table to
recover their throughput.

In-tree SSM kernels also use `autotune_configs()` at decoration time. That helper
uses the explicit deterministic-mode setter or PyTorch's deterministic flag and,
if already installed, the policy's block sizes. An import-time singleton cannot
later recover its discarded candidates.

### cuTile linear-attention kernels (cudnn-frontend)

The cuDNN frontend's cuTile engine for GDN and KDA (the engine Transformer
Engine's `GatedDeltaNetAttention` reaches outside the FROST envelope) times
`occupancy x num_worker_warps` launch candidates per process, and the
worker-warp count changes the summation tree of the kernels that reduce with
`ct.sum`. cudnn-frontend exposes two hooks on that launch
(NVIDIA/cudnn-frontend#1735), and `megatron/core/tuning/cutile.py` binds them to
the installed policy with the same modes, tables and diagnostics: `pinned` runs
the table entry, or the sweep's first candidate (occupancy 1, 4 worker warps)
when the table misses; `record` captures the timed winners into the same
per-rank recording, so one `merge` builds a table that covers Triton and cuTile
kernels alike; every choice is logged for the agreement check. Kernels are
keyed by their qualified name (`cudnn.linear_attention.cutile.kernels.gdn.<kernel>`)
and the launch's shape key, which carries no device. The scope prefix is `cudnn`,
part of the default `modules`; a launch script that spells its own
`--triton-autotune-modules` list must add it (or `cudnn.linear_attention`), or the
cuTile kernels keep their timed picks and stay out of the agreement check.
A cudnn-frontend without the hooks keeps its timed picks, with one warning.
cudnn-frontend consults the hooks only when a shape misses its launch cache, so
every policy change drops that cache: a pick timed before `install(mode="pinned")`
does not outlive the installation on any rank. Hooks another host installed
before Megatron are left in place while the policy does not intercept, and
restored when an intercepting policy is replaced by one that does not.
The packaged `sm103` table carries entries for every cuTile kernel the GDN
and KDA plans launch, the Q/K normalization kernels of `use_qk_l2norm_in_kernel`
included. The launch key names the heads, head dims, tile sizes and dtype, not
the token count or batch, so a GB300 record sweep over eight shapes, two dtypes
and 15 repeats covers a kernel with few keys: each recorded key carries its
majority winner over the repeats (one timing per key and repeat), and a wildcard carries the majority over the head-dim-128
keys for any other. Several winners follow the head dim (for the l2norm
backward kernel occupancy 4 wins the vote of every head-dim-128 key and
occupancy 8 wins every head-dim-64 key, 15 of 15 for all but one key; the
forward kernel is 8 at head dim 64 in every repeat and a near-even split at
head dim 128, where occupancy 8 won 18 of 30), which is why the keys are listed
rather than one wildcard. A pinned run on GB300
therefore never falls back to the first candidate (the fallback costs up to
28% on the GDN forward output kernel at 4k tokens). `sm100` has no cuTile
entries yet: record one on a B200 and merge it. A key from a user table takes
precedence over the packaged one.

## Modes and precedence

| Mode | Behavior |
|---|---|
| `None` (default) | Derive from recording and determinism settings. |
| `auto` | Triton chooses normally; optional diagnostics observe its choices. |
| `pinned` | Select one valid candidate without timing. |
| `record` | Triton chooses normally and the adapter records winners. |

An explicit mode wins. Otherwise, `record_path` selects `record`; otherwise,
the `deterministic` argument of `install` (`--deterministic-mode` in training)
or PyTorch's deterministic flag selects `pinned`; ordinary execution uses
`auto`. Recording intentionally permits benchmarking and requires a file prefix.
`MAMBA_DETERMINISTIC` does not select `pinned`: it only controls the external
`mamba_ssm` package, and the adapter logs a notice when it is set while the
policy resolves to `auto`.

## Recording and using a table

```bash
# Record representative workload shapes; the recording path is a file prefix.
uv run python -m torch.distributed.run ... pretrain_gpt.py ... \
    --triton-autotune-mode record --triton-autotune-record-path /tmp/rec

# Inspect disagreements and combine per-rank captures by majority vote.
uv run python -m megatron.core.tuning report /tmp/rec.rank*.json
uv run python -m megatron.core.tuning merge /tmp/rec.rank*.json \
    -o ~/.mcore/tuning/sm103.json

# Use the recorded selections without benchmarking.
uv run python -m torch.distributed.run ... pretrain_gpt.py ... \
    --triton-autotune-mode pinned --triton-autotune-table-path ~/.mcore/tuning
```

Record on the target architecture with the intended package versions and
workload, keeping the kernel's candidates available. Some external libraries
reduce candidates at import time; recording cannot restore them, and autotuners
left with a single candidate are not recorded, since nothing was timed. Winners
are recorded under the qualified kernel name (`module.function`), so kernels
that share a function name in different packages keep separate entries; lookup
also accepts the bare function name used by older tables.

`record_path` is a file prefix: `~` is expanded, and a path ending in a
separator is rejected. Its directory is created and checked for write access
when the policy is installed. Each rank writes `<record_path>.rank<N>.json`, with
the rank read from the process group while recording, on normal process exit;
the file is replaced atomically, and a failed write is logged. Abnormal
termination can lose captures. Merge in the recording environment so recorded
package versions describe that environment.

Tables are named for their architecture, such as `sm100.json` or `sm103.json`.
The first matching file in `table_path` wins; packaged files are searched last.
Missing directories and files whose recorded `arch` differs from their name are
skipped with a warning. Files do not overlay one another, so preserve existing
entries when extending a table. The merge command combines raw per-rank captures
and overwrites its output; it rejects table files, truncated captures, and an
`--arch` the captures do not contain, naming the offending input.

Entries store `kwargs`, `num_warps`, `num_stages`, `num_ctas`, `maxnreg`, and
`ir_override`. Lookup matches these against live candidates, preserving their
hooks; it cannot introduce new candidate configurations. Unmatched entries
follow `on_miss`. Majority vote resolves ties by serialized configuration and
does not establish global performance optimality. A version mismatch warns;
bundled tables have empty version metadata and provide no compatibility proof.

An entry keyed `*` applies to every tuning key of its kernel that has no entry of
its own. The packaged MLA RoPE and mHC entries come from two sweeps that timed
every candidate at 2k, 8k and 32k tokens, since the token count is not part of
these kernels' tuning keys, keeping the config with the smallest worst-case
slowdown: one `*` entry per kernel, plus an entry for each swept shape whose own
best config beats `*` there by more than 5%. They were measured on `sm103`; the
`sm100` entries are copies that have not been measured on that architecture.

## Diagnostics and configuration reference

The adapter logs a choice once, when it is made: the first pinned selection
for an autotuner, architecture, and tuning key, or a new timed winner of a
covered kernel. Steady-state launches do no bookkeeping. Kernels outside the
scope and config-invariant kernels are not logged.

`verify_choices(group=None)` exchanges the choices each rank made since the
previous check and compares them, for matching architecture, qualified kernel
name, and tuning key, with each other and with those already agreed on. Once
every kernel and shape has been seen, a check moves an empty payload. Ranks that
did not execute a key are excluded from that comparison. Agreement does not prove
equal coverage, cross-run repeatability, or numerical equality.

Call verification where all group members participate, such as a step boundary.
Megatron training calls `maybe_verify_choices(iteration)` every step;
`verify_every=N` enables checks every N steps. A disagreement is logged once, on
the group's first rank; `verify_strict=True` raises on every rank instead.
Enumeration logs, on each rank, every multi-config autotuner reached and whether
it is pinned, timed because it is config-invariant, or outside the scope. The
adapter reports through the `logging` module rather than `warnings`, so launcher
warning filters do not hide it. Chaos mode deliberately makes ranks choose
different configs; use it only as a diagnostic in pinned mode.

The training arguments are generated from `AutotunePolicy`: each field has a
`--triton-autotune-<field>` argument (underscores become hyphens) whose help is
the field's docstring, for example `--triton-autotune-on-miss error` or
`--triton-autotune-verify-strict`. Tuple fields take several values
(`--triton-autotune-modules mamba_ssm transformer_engine megatron.core cudnn fla my_package`),
`--triton-autotune-config-invariant` without names pins every kernel in scope,
and `--triton-autotune-block-sizes` takes `NAME=VALUE` pairs such as
`BLOCK_C=512 BLOCK_S=1`.

Configure this policy through Python, training arguments, or YAML. In YAML, a
`null` value means the default, and a mistyped value (such as a quoted `"false"`
for a boolean) or an unknown key is rejected. External libraries may have their
own environment controls. Per-rank recordings and the chaos diagnostic use the
process-group rank, falling back to the launcher's `RANK` or `SLURM_PROCID`.

## Upstream path

Package-owned selection/pruning hooks are preferable to a process-wide adapter.
Triton's `prune_configs_by` supplies a hook, but older versions still benchmark
a sole surviving candidate. Until supported dependencies consistently skip that
benchmark and expose policy hooks, `interception.py` provides the adapter.
