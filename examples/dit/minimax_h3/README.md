# MiniMax H3 DiT training

This example trains the MiniMax H3 diffusion transformer on cached video/audio
latents and text features. It includes the 50-layer, 33.123B-parameter model,
native Megatron-FSDP v2, and a small proxy for checking the training interface.
It does not run text encoders, VAEs, or a generation pipeline.

## Model organization

The shared implementation lives in `megatron/core/models/dit/`:

- `config.py`: `DiTConfig` architecture and `DiTDataLayout` positional settings.
- `model.py`: `DiTModel`, its text refiner, and `DiTModelSubmodules`.
- `transformer_block.py`: shared layer construction, execution and recomputation.
- `transformer_layer.py`: `DiTTransformerLayer` and its configurable submodules.
- `layers.py`: attention, feed-forward, three-axis RoPE, timestep encoding,
  and AdaLN components.
- `noise.py`: base noise-ratio sampling, modality shifts and flow targets.
- `batch.py`, `packing.py`, `context_parallel.py`, `loss.py`, and `flops.py`:
  packed inputs, CP partitioning, loss, and model FLOPs estimates.
- `minimax_h3_spec.py`: the only H3-named core model file. It supplies DiT-specific
  defaults, data layout, component choices, and FP32 preservation policy.

`get_minimax_h3_config(**overrides)` returns DiT-specific H3 defaults. Common
transformer dimensions and primary normalization epsilon live only in the
separately supplied native `TransformerConfig`. `get_minimax_h3_model_spec(config, dit_config)` specifies all model
components through native `ModuleSpec`; `build_minimax_h3_model` builds that
specification. Generic model/component files do not import the H3 specification.

The trunk and text refiner both use `DiTTransformerLayer`.
`get_minimax_h3_layer_spec(config, dit_config)` selects affine RMSNorm,
Q/K-normalized attention, SwiGLU and six-vector timestep/modality modulation.
The same factory with `modulated=False` selects the unmodulated text refiner;
its runtime configuration uses CP1.

Another modulation implementation can be supplied through
`DiTTransformerLayerSubmodules.modulation`. It must return the documented six
compact shift/scale/gate tables. Model-level specifications independently select
time/rotary encoding, projections and output normalization. The supported model
remains a packed single-stream audio/video DiT; this interface does not imply
support for every DiT topology.

Training uses `DiTModelConfig`, `DiTModelBuilder`,
`DiTDataConfig` and `DiTTrainingConfig`. Model configuration contains the
native transformer config, DiT-specific fields and component specification;
source/loader settings live in `cfg.data`, and noise policy
lives in `cfg.train.noise`. Both example YAML files select H3 through
`spec: [megatron.core.models.dit.minimax_h3_spec, get_minimax_h3_spec]`,
equivalent to the native two-part `--spec` argument. They supply independent
model dimensions, RoPE dimensions/base and sequence capacity. The H3 factory
publishes its fixed layout through
`get_minimax_h3_spec.metainfo["data_layout"]`. The generic argument adapter
reads this metadata before building the complete typed config and derives
modality count as `max(tags) + 1`, which is 3 for H3's video/text/audio tags
0/1/2. Layout and modality count have no CLI options. The factory remains
deferred until model construction, when it returns a native `ModuleSpec`
selecting H3 components; it does not supply model-dimension defaults.
Time-embedding hidden width defaults to native hidden size. The CLI uses
native `--norm-epsilon` for layer, QK and final norms.
`pretrain_dit.py` and its argument adapter have no H3 preset selector.
Released checkpoint mapping and H3 recipes stay in this model-specific
example directory.

Parameter paths, initialization order and H3 arithmetic are retained by source
inspection. The model/spec refactor has not received runtime acceptance; the
current validation scope below applies.

## Training structure and supported options

The entrypoint follows the native GPT training lifecycle. Its main function
logs the same PyTorch/MCore/Transformer Engine versions, records startup
timestamps, and marks the dataset provider as distributed-aware with `setattr`.
DiT completes YAML/CLI parsing and validation before establishing the native
restart wrapper, passing `args=args` so the wrapper reuses the parsed arguments
without parsing again. Importing the entrypoint alone does not set the provider
marker. Argument adapters live
in `megatron/training/argument_utils.py`; model dimensions and sequence capacities
come from explicit YAML or CLI options, independently of component selection
by `--spec`.
`megatron/training/datasets/dit_provider.py` owns dataset construction and
logical-index mapping. `pretrain_dit.get_batch()` prepares noise and packed
inputs, applies CP sharding and transfers the batch to CUDA. `forward_step()`
uses the native batch timer and straggler detector around batch preparation
and model execution. The main function injects the loss callback through
`partial(forward_step, loss_func=loss_func)`, preserving DiT's modality-aware
loss and two-item return contract. GPT and DiT share `training.losses.validate_loss()`,
including the configured spiky-loss factor, while retaining their own losses.

The trunk and refiner use a shared `DiTTransformerBlock`. It retains the
existing numeric parameter paths and re-enters each layer's `__call__` during
checkpoint replay. Supported activation policies are no recomputation or
`full/uniform/1`; other recomputation policies and CPU activation offloading
are rejected. The H3 spec rejects normalization settings other than RMSNorm.

Raw callback batches support skipped iterations with TP=PP=1 and static CP.
The native skip path advances each local iterator once per microbatch without
GPT tensor transfer or noise generation. The normal training loop continues
to own consumed/skipped sample counters, including tracker-requested skips.

Native in-process restart wrapping is connected. `--use-checkpoint-args`
remains unsupported: the native checkpoint argument whitelist does not restore
the complete DiT architecture, data and noise configuration. Resume from
the same complete YAML configuration, including spec, dimensions, data and
noise settings, with the checkpoint settings described below.

## Configuration files

[full.yaml](full.yaml) holds the complete-model settings shared by the 32- and
64-GPU launch paths. [debug_1gpu.yaml](debug_1gpu.yaml) holds the random-init
single-GPU proxy settings. Both use the DiT `--yaml-cfg` interface with seven
groups: `model`, `data`, `noise`, `training`, `parallel`, `checkpoint` and
`logging`. Each group is one mapping of existing CLI option names, replacing
hyphens with underscores. These are option names, not internal argparse
destination names or typed-config field names; for example,
`no_gradient_accumulation_fusion: true` enables the corresponding negative flag.

Sequences use YAML lists, including the two-part `spec` and `dit_rope_dims`.
For boolean options, `true` applies that option's action and `false` applies
its opposite state. Explicit CLI arguments override YAML values as an API
capability; the launchers append user arguments last. The training examples
below keep static settings in YAML. Data and output paths and torchrun
environment settings remain shell-supplied; a copied resume YAML can also set
its checkpoint load path. The two provided YAML files contain no
machine-specific paths. Environment interpolation and file includes are
unsupported.

This grouped CLI YAML is distinct from the legacy `language_model` YAML format,
typed checkpoint `run_config.yaml`, and toolkit recipe YAML. Fixed H3
layout/count metadata remains in the spec and is not repeated in either file.

For a variant, copy the appropriate **complete** YAML and edit the existing
groups in that copy, then select it with `--yaml-cfg`. The YAML fragments below
show only keys to change or add; they are not standalone launch files. Keep
all unshown keys and avoid adding a second copy of an existing group.

## Environment and data

Use an environment that satisfies this checkout's Megatron training dependencies,
with CUDA-enabled PyTorch, Transformer Engine fused attention, and safetensors
for checkpoint conversion. The distributed examples target H100 80GB GPUs.
All nodes must see the same code, dataset, checkpoint, and output paths.
No scheduler, container registry, or external launch toolkit is required.

Both launch scripts supply the ultraVideo cache through `--data-path "$DATA_PATH"`.
No dataset selector is required. The reader handles the original 124-frame
cache selection; sample metadata and tensors provide spatial geometry and text
lengths. The model's
`seq_length: 38144` is a capacity limit. Both YAML files explicitly supply
H3 video/audio shifts 12.0/3.0 in the `noise` group; the generic shift defaults
are 1.0.

The full model uses 50 layers, hidden size 5376, 56 attention heads of width
128, FFN width 14336, two refiners, frequency embedding width 256,
time-embedding output width 2688 and `dit_rope_dims: [32, 32, 32]` in
`full.yaml`. The root `debug_1gpu.sh` loads `debug_1gpu.yaml`: 2 layers, hidden
size 128, 2 heads of width 64, FFN width 256, one refiner, frequency width 16,
time-embedding output width 64 and `dit_rope_dims: [4, 4, 4]`. The derived
time-embedding hidden widths remain 5376 and 128 respectively.

`--dit-rope-dims T H W` specifies actual rotary channels for the temporal,
height and width axes. Each dimension must be a nonnegative even integer,
and their sum must not exceed the attention head width. Equal sum rotates
the full head; a zero dimension disables that axis, and `0 0 0` disables RoPE.
The H3 and proxy settings preserve their previous 96- and 12-channel totals.
Fixed RoPE coordinates and keyframe timing come from H3 spec metadata.
The full and proxy models retain these input and positional values:

| Fields | Values |
|---|---|
| Video/audio channels, patch size, text width | 24 / 32, (1, 2, 2), 5120 |
| RoPE base; shared CLI normalization epsilon | 10000; 1e-5 |
| H3 video/text/audio tags | 0 / 1 / 2 |
| RoPE frame rescale, frames per latent, spatial scale | 1.6666666666666667, (1, 4, 4, 4, 4), 32 |
| Audio RoPE step, keyframe timestep | 1.0, 0.999 |

The YAML files keep explicit projection dimensions, RoPE dimensions/base,
RMSNorm and SwiGLU. The H3 spec supplies the tags, coordinate settings and
keyframe timestep above; these fixed values and modality count are not
repeated in the launcher or model YAML. Codec rates, channel layout,
spatial stride and temporal chunk mapping belong to the dataset; they are not
model launch arguments.

Both YAML files use the native uniform timestep default. Select logit-normal
sampling in a complete copy's `noise` group, as shown in the
[noise configuration example](#native-arguments-and-metrics) below.
`dit_logit_mean` and `dit_logit_std` default to 0 and 1.

These select the base noise ratio `u`: uniform uses `u ~ Uniform(0, 1)`;
logit-normal uses `u = sigmoid(mean + std * z)`, with `z ~ Normal(0, 1)`.
Video and audio share the same sampled `u` per sample and the same distribution
parameters, but use separate Gaussian noise tensors. Each modality then uses
`sigma = shift * u / (1 + (shift - 1) * u)` and `model_t = 1 - sigma`.
Both YAML files keep video/audio shifts at 12/3.
Selecting logit-normal changes the training distribution; no convergence or
performance benefit has been established. The dataset continues to return
raw cached tensors.

`DATA_PATH` is the root of the original **ultraVideo** cache. Here, ultraVideo
names the implemented adapter for pre-encoded video, audio, and text caches;
it is not a loader for arbitrary video files. Supply its root through the
native `--data-path`. This entrypoint accepts one ultraVideo root, without a
dataset selector. No generated training JSONL or preparation step is required.

The reader joins the existing
`ultravideo_prompts/ultravideo_index_to_clipid.jsonl` mapping with
`real_latents/manifest_rank*.jsonl`. It visits sorted manifest filenames and
preserves row order within each file, selecting the 124-frame real clips.
All selected clips are available for training; no validation/test split is
created and no teacher/distillation tensors are read. Flat and suffix-sharded
cache files are supported. The dataset owns sample geometry; `cfg.data`
holds the source and loader settings. `cfg.train.noise` holds the separate
`DiTNoiseConfig` sampling and shift settings.

Each selected sample has video latents `[24,37,48,84]`, audio latents
`[2,207,32]`, and text features `[1,L,5120]`. UltraVideoDataset returns
these tensors unchanged as video_latent, audio_latent, prompt_embeds, and
text_token_tags, with clip/caption identifiers. The model batch module handles
layout conversion, flow noise, and packing. Conditioning belongs to each sample:
a `keyframes` tensor and vision-tagged text features supply first/last-frame
conditions; samples without keyframes contain text-only features. There is
no global task selector, so cached samples are not relabeled by a run flag.
Training requires real ultraVideo caches. Mock training data and the native
`.pt` sample-directory interface are not supported. Synthetic tensors remain
test fixtures only.

In the inspected release, text lengths span 92–412 and the longest document has 38,122 tokens. The sequence
capacity of 38,144 does not pad samples to capacity. CP may add a small
per-document alignment tail as described below.

Training shuffles the original sample index once per epoch with a local seed
derived from the training seed and epoch. The native consumed-sample counter
selects the logical position after a restart, and flow-noise seeds use that
logical index. The raw reader itself preserves source order; this mapping
does not apply additional data-parallel sharding.

Real-cache evaluation is unsupported until a separate real validation source
is provided. Both scripts set `--eval-iters 0`. The earlier
explicit train/valid manifest interface and automatic holdout are removed.

## Convert pretrained weights

Run these commands from the Megatron-LM repository root. `--source` points to
the Diffusers **transformer component** containing `config.json` and safetensors,
not the top-level model directory or the original fused-QKV checkpoint.

```bash
python -m examples.dit.minimax_h3.convert_checkpoint \
    --source /path/to/diffusers/transformer \
    --upstream /path/to/MiniMax-H3/FL2VA/transformer \
    --validate-only

OMP_NUM_THREADS=1 torchrun --standalone --nproc-per-node=8 \
    -m examples.dit.minimax_h3.convert_checkpoint \
    --source /path/to/diffusers/transformer \
    --upstream /path/to/MiniMax-H3/FL2VA/transformer \
    --output /path/to/new/native_checkpoint
```

`--upstream` is optional and checks the relationship to the original checkpoint
when supplied. Conversion uses CPU processes and writes a model-only native
`fsdp_dtensor` checkpoint at iteration zero; it does not create Adam or RNG
state. For the released model, eight converter processes each retain about
8.3 GB of model tensors, with additional memory for temporary tensors, PyTorch,
and filesystem caching. The converter validates all parameter names, shapes,
and FP32/BF16 boundaries.

## Fine-tune on 32 or 64 H100 GPUs

`train_fsdp.sh` loads `examples/dit/minimax_h3/full.yaml` with `--yaml-cfg`
and runs one `python -m torch.distributed.run` invocation. Run it **once on
every node**, with its own `NODE_RANK`. The default is four nodes with eight
GPUs each. Use `NNODES=8` on all nodes for 64 GPUs; the same YAML is reused.

```bash
export DATA_PATH=/shared/data/ultraVideo
export PRETRAINED_CHECKPOINT=/shared/checkpoints/h3_native
export OUTPUT_DIR=/shared/outputs/h3_finetune
export NNODES=4
export MASTER_ADDR=node0.example.org MASTER_PORT=29500
export NODE_RANK=0  # Set 0, 1, 2, or 3 on the respective node.

bash examples/dit/minimax_h3/train_fsdp.sh \
    --yaml-cfg examples/dit/minimax_h3/full.yaml
```

`DATA_PATH`, `PRETRAINED_CHECKPOINT` and `MASTER_ADDR` are required.
`NNODES`, `NODE_RANK`, `MASTER_PORT`, `OUTPUT_DIR` and `PYTHON` select launch
coordinates, paths and the interpreter. Static training options are in the
selected complete YAML; paths are passed directly by the script. The YAML
loader does not expand environment variables.

By default, the full recipe uses TP=PP=CP=EP=1, DP32 or DP64, microbatch size 1,
global batch size 64, BF16 trunk computation, FP32 precision boundaries and
optimizer/gradient state, full block recomputation, and no CUDA graphs.
It runs 200 updates with Adam, LR 1e-6, ten warmup updates, cosine decay to
1e-7 and checkpoint saves every 100 updates. Real-data evaluation is disabled.
These are starting configurations, not a guarantee of convergence or throughput
in a different environment.

The script passes the run's checkpoint directory to both `--save` and `--load`,
and supplies `--pretrained-checkpoint` as the initial weights-only fallback.
With no run checkpoint, native loading initializes from the converted weights.
On a later launch, it resumes the run's optimizer, scheduler and RNG state.
`--use-checkpoint-opt-param-scheduler` preserves the saved schedule, which takes
precedence over ordinary LR arguments on resume. Select a new `OUTPUT_DIR` to
start a new fine-tune. There is no global fine-tune/reset flag.

Keep the same environment and output directory to resume, including the
required `PRETRAINED_CHECKPOINT` variable. To continue a completed 200-update
run for one more update, copy the complete `full.yaml` to
`examples/dit/minimax_h3/h3_resume.yaml` and change its existing training group:

```yaml
training:
  train_iters: 201
```

Keep the existing `checkpoint.use_checkpoint_opt_param_scheduler: true` and
the other schedule settings. Then launch with the same output directory:

```bash
bash examples/dit/minimax_h3/train_fsdp.sh \
    --yaml-cfg examples/dit/minimax_h3/h3_resume.yaml
```

Keep the same original cache index, complete model configuration and sampling
settings when resuming. Historical checkpoints from the earlier holdout or
prepared-manifest paths are not equivalent data-order resumes under this
all-clips interface. Strict FSDP DTensor loading remains enabled by the native
configuration default. This example does not establish bitwise replay of every
data-parallel rank's RNG.

## Eight-GPU proxy recipe

The separate toolkit recipe
`minimax_h3_dit/h100/fsdp_8gpu_ultravideo_proxy_cp2` retains the random-init
two-layer, hidden-128 proxy with real cache geometry. It uses eight GPUs,
CP2, DP4, MBS1 and GBS16. It is an untested candidate for the current source,
and does not run the released 33B model on eight GPUs. The complete-model
script and single-GPU debug script do not select this recipe.

## Context parallelism candidates

The full configuration defaults to CP1. For an untested 32-GPU CP2 candidate,
copy the complete `full.yaml` to `examples/dit/minimax_h3/h3_cp2.yaml` and edit its
existing parallel group:

```yaml
parallel:
  context_parallel_size: 2
  cp_comm_type: [p2p]
```

`cp_comm_type` is a list because the native option accepts one or more values.
Use the preceding four-node environment, select a new output directory on
every node, and launch the complete copy:

```bash
export OUTPUT_DIR=/shared/outputs/h3_finetune_cp2
bash examples/dit/minimax_h3/train_fsdp.sh \
    --yaml-cfg examples/dit/minimax_h3/h3_cp2.yaml
```

With TP=PP=EP=1, `DP = total GPUs / CP`. CP must divide the GPU count, and
`GBS % (DP * MBS) == 0`. This candidate has DP16, MBS1, GBS64 and four
accumulation steps. CP ranks share a document; DP counts independent document
replicas. Output directories are selected explicitly; there is no automatic
CP suffix. Retain the same topology for training-state resume; a CP topology
change is not an accepted optimizer/RNG resume path.

For static CP greater than 1, H3 uses Transformer Engine BF16 attention with
native `p2p` communication. Each document is padded only to a multiple of
`2 * CP` and partitioned into native zigzag local slices. Padding is excluded
from attention and loss. The text refiner remains fully replicated with CP1
attention, while the main transformer uses CP. This does not alter original
cache tensors, introduce teacher inputs, or create a data split.
Dynamic CP and communication modes other than p2p are not supported.
Sequence capacity remains explicitly 38144 and must satisfy native `2 * CP`
alignment validation. Real documents are padded only to their own aligned
length, not to capacity.

Loss element counts reduce across DP and CP. The H3 loss helper scales by
DP only, because the native training schedule already supplies the CP factor.
These implementation contracts and candidate recipes have not passed CPU or
GPU acceptance in this revision; historical CP1 loss/MFU results do not
establish CP2 correctness, fit or performance.

## Single-GPU debugging

The repository-root `debug_1gpu.sh` loads
`examples/dit/minimax_h3/debug_1gpu.yaml` and launches one process with
standalone torchrun. It uses CP1 on one H100 80GB GPU and keeps the real
124-frame 768x1344 ultraVideo samples, two transformer layers, hidden size
128, and Megatron-FSDP v2. It starts from random weights and does not load
a checkpoint by default.

Run from the repository root inside the training environment on a GPU node:

```bash
DATA_PATH=/shared/data/ultraVideo \
    OUTPUT_DIR=/shared/outputs/h3_debug_1gpu \
    bash debug_1gpu.sh --yaml-cfg examples/dit/minimax_h3/debug_1gpu.yaml
```

The script defaults to the configured ultraVideo cache and GPU 0; override
`DATA_PATH`, `OUTPUT_DIR` or `CUDA_VISIBLE_DEVICES` as needed. It runs two
optimizer updates with MBS=GBS=1 and saves checkpoint 2. Evaluation is
disabled. Data loading runs in the training process (`num_workers=0`);
activation recomputation and CUDA graphs are disabled. To extend the run,
change `training.train_iters` in a complete YAML copy. Set
`CUDA_LAUNCH_BLOCKING=1` when diagnosing CUDA failures; it slows execution.

To debug checkpoint loading with the same single-GPU topology, copy the
complete `debug_1gpu.yaml` to `examples/dit/minimax_h3/h3_debug_resume.yaml`. Change
or add these keys in its existing groups, using the actual load path:

```yaml
checkpoint:
  load: /shared/outputs/h3_debug_1gpu/checkpoints
  exit_on_missing_checkpoint: true
  use_checkpoint_opt_param_scheduler: true
training:
  train_iters: 3
```

Then launch the complete copy:

```bash
DATA_PATH=/shared/data/ultraVideo \
    OUTPUT_DIR=/shared/outputs/h3_debug_1gpu \
    bash debug_1gpu.sh --yaml-cfg examples/dit/minimax_h3/h3_debug_resume.yaml
```

Released full-model weights do not fit this proxy's parameter shapes.
This small recipe checks training behavior; its loss and throughput do not
represent pretrained full-model convergence or performance.

Before the current original-data and sampling refactor, a one-H100 smoke run
passed two updates, repeated evaluation and native checkpoint saving with
this proxy configuration. Reported peak PyTorch allocated memory
was 760 MiB and total device memory was about 3.8 GiB in that environment.

## Native arguments and metrics

Both scripts prepend the repository root to `PYTHONPATH` and select a
complete configuration with `--yaml-cfg`. For a logit-normal full-model
candidate, copy `full.yaml` to `examples/dit/minimax_h3/h3_lognormal.yaml` and add
these keys to its existing noise group, retaining the video/audio shifts:

```yaml
noise:
  dit_timestep_distribution: logit-normal
  dit_logit_mean: 0.0
  dit_logit_std: 1.0
```

With the full-run environment set on every node, use a new output directory:

```bash
export OUTPUT_DIR=/shared/outputs/h3_finetune_lognormal
bash examples/dit/minimax_h3/train_fsdp.sh \
    --yaml-cfg examples/dit/minimax_h3/h3_lognormal.yaml
```

Keep a complete, consistent configuration when changing architecture, topology,
sampling or checkpoint settings. CLI overrides remain available through the
API; these examples put their static training choices in YAML.

The log reports video/audio MSE and actual-document
`dit model FLOPs per sample`. Historical logs used the name
`h3 model FLOPs per sample`; their recorded metrics are unchanged.
Training FLOPs accounting uses the actual packed-document lengths. A
model-MFU calculation must use those FLOPs and measured iteration time, and
explicitly exclude recomputation from the model-FLOPs numerator.

## Validation scope

The current original-data reader, per-epoch sampling, CP implementation,
model/layer/spec refactor, direct native ModuleSpec selection with explicit
architecture arguments and fixed spec layout metadata, per-sample conditioning,
separate noise module and selectable timestep distribution, shared Block,
GPT-aligned training adapters, skip/loss
handling, the real-data-only dataset interface, dataset-owned codec geometry,
simplified CLI defaults, per-axis rotary dimensions and spec-derived layout/count,
actual-length training FLOPs accounting, and the grouped YAML/full/debug launch
scripts and configurations have **not been tested**.
No shell checks,
command rendering, import/parser checks, CPU tests, or GPU jobs were run for
this revision. The user has removed the reader-constructor breakpoint from
the current working tree; that edit is preserved.

Before these data changes, the simplified-reader source passed 35 CPU tests
without skips, covering model/reference forward and gradients, real-cache
fixtures, variable-length dataloaders, configuration roundtrips, distributed
loss, and standalone checkpoint conversion. H3 FSDP block registration and
collection also passed a CPU check. Six real-cache reads preserved that
earlier reader's packed inputs and flow targets bitwise. Those checks do not
validate the current all-clips selection or shuffled sampling behavior.

The former full32/full64/proxy8/resume32 commands passed native parsing and
typed model configuration checks. Earlier GPU acceptance on main baseline
`ffd1cf91b3782f37b56a05ecba6862c56081a21b` covered two-H100 FSDP/TE parity,
a tiny checkpoint roundtrip and resumed update, and an eight-H100 real-cache
proxy run with two updates, validation, and a checkpoint save. The later
one-H100 result above also predates the current data and CP changes. These historical
results are not current-source GPU acceptance or full-model convergence,
restart, or MFU measurements.
