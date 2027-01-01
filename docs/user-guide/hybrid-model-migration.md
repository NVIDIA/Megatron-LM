{/*
   Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
   NVIDIA CORPORATION and its licensors retain all intellectual property
   and proprietary rights in and to this software, related documentation
   and any modifications thereto. Any use, reproduction, disclosure or
   distribution of this software and related documentation without an express
   license agreement from NVIDIA CORPORATION is strictly prohibited.
*/}

# Migrate from GPTModel to HybridModel

This guide describes how to replace a Megatron Core `GPTModel` with a
`HybridModel`, convert an existing distributed checkpoint, and start or resume
training with the converted weights. The conversion stays in Megatron's
distributed-checkpoint format; it does not use Hugging Face as an intermediate
format.

## 1. What Is HybridModel?

A standard `GPTModel` decoder layer contains both a self-attention sublayer and
an MLP or MoE sublayer under one layer index. `HybridModel` instead builds an
ordered stack in which every position represents one layer family. The order is
described by `--hybrid-layer-pattern`:

| Symbol | Layer family |
|--------|--------------|
| `M` | Mamba-2 state-space layer |
| `G` | Gated Delta Network (GDN) layer |
| `*` | Self-attention layer |
| `D` | DeepSeek Sparse Attention (DSA) layer |
| `-` | Dense MLP layer |
| `E` | Mixture-of-Experts (MoE) layer |

One pattern symbol is one HybridModel layer. Consequently, one GPT transformer
block becomes two HybridModel layers when preserving the original architecture:

| Source architecture | Equivalent HybridModel pattern | Hybrid layer count |
|---------------------|--------------------------------|--------------------|
| Two dense GPT blocks | `*-*-` | 4 |
| Two all-layer MoE GPT blocks | `*E*E` | 4 |

For example, source GPT layer 0 is split between Hybrid layers 0 and 1:
its attention parameters move to the first `*`, and its MLP parameters move to
the first `-` or `E`. Source GPT layer 1 maps to the next pair, and so on.

The pattern can also describe execution layout. A `|` marks a pipeline segment
boundary, and `/` introduces a repeated Multi-Token Prediction (MTP) pattern.
For example, `*-*-|*-*-` places four GPT-equivalent blocks across two pipeline
segments. Separators do not count as layers. Square brackets mark which layers
the EP-overlap scheduler runs together. See [Bracketed layer groups](#bracketed-layer-groups).

HybridModel provides the following benefits:

- Different layer families can be composed in one model without forcing every
  decoder block to have the same structure.
- Attention and dense or expert MLP layers can be placed and configured
  independently.
- Mamba, GDN, standard or DeepSeek attention, dense MLP, and MoE layers can use
  one pattern-driven model interface.
- Patterns that include Mamba can replace some quadratic attention layers with
  subquadratic sequence mixing and fixed-size recurrent inference state.
- Pipeline and virtual-pipeline segmentation can be expressed with the model
  pattern instead of a separate layer layout.
- The same model abstraction can describe a pure transformer (`*-` repeated),
  a pure Mamba model, or a heterogeneous architecture.

These capabilities do not imply an automatic throughput or quality improvement.
An architecture-preserving `*-` or `*E` migration should be validated for
numerical equivalence, and a pattern that adds another layer family should be
treated as a new architecture and benchmarked independently.

### Bracketed layer groups

With `--overlap-moe-expert-parallel-comm`, square brackets mark consecutive
layers that share one 1F1B schedule entry. For example, `[M*E]` groups Mamba,
attention and MoE so the scheduler can overlap one microbatch's MoE all-to-all
with another microbatch's compute. An unbracketed layer gets its own entry.

`[*E][*E]` and `*E*E` both register four physical layers under `decoder.layers`.
They have the same eager forward path, module names and layer numbers. You can
load a checkpoint saved with either pattern into the other and use different
groupings on the trainer and receiver during live weight refit. FP8 layer ranges
and hash-routed MoE thresholds refer to the physical layer numbers.

Groups have the following constraints:

- A group cannot be empty or nested, cannot span a `|` pipeline boundary, and
  cannot appear in an MTP pattern.
- An MoE layer must be the last layer of its group.
- EP overlap requires built-in layers. It does not support MTP, mHC connections,
  wide residual streams or MoE shortcut connections.

Code that reads a pattern segment parses it with `HybridLayerPattern.parse()`.
`layers` lists one symbol per physical layer, and `schedule_group_sizes` lists
the number of layers in each schedule entry. `validate_segment_layers()` and
`select_pipeline_segment()` return one layer config per physical layer, so their
callers do not handle brackets.

## 2. How to Convert a Checkpoint

There are two ways to bring `GPTModel` weights into a `HybridModel` run. Both
stay in Megatron's distributed-checkpoint format and can reshard across a
different tensor, pipeline, expert, or FSDP layout on the following load.

- **Option A — translate at load time (no separate step).** Start the hybrid
  run directly against the GPT checkpoint. The hybrid model retargets its own
  checkpoint state dict at the GPT checkpoint's keys during loading, so no
  second copy is written to disk. This supports both `torch_dist` checkpoints
  and Megatron-FSDP `fsdp_dtensor` checkpoints, including their optimizer
  state. This path also supports patterns that contain layer families with no
  GPT counterpart, such as Mamba (`M`) positions, which keep their fresh
  initialization.
- **Option B — convert offline to a new checkpoint.** Use
  [`tools/checkpoint/gpt_hybrid_conversion.py`](https://github.com/NVIDIA/Megatron-LM/blob/main/tools/checkpoint/gpt_hybrid_conversion.py)
  to write a standalone `HybridModel` checkpoint whose keys already match the
  hybrid layout. Use this when you need a persisted hybrid checkpoint, an
  architecture-preserving `*-` or `*E` copy, or a target you can inspect before
  training. This path only supports `*-` and `*E` layouts.

### Option A: Translate at load time

Load-time translation is handled by
[`megatron/core/dist_checkpointing/gpt_checkpoint_interop.py`](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/dist_checkpointing/gpt_checkpoint_interop.py).
It triggers automatically when a non-hybrid (GPT) checkpoint is loaded into a
`HybridModel` run: for `torch_dist`, the run's model and optimizer sharded
state dicts are rewritten onto the GPT checkpoint's layer keys, in either the
homogeneous-layer format or the indexed format that GPT saves for
non-homogeneous layers; for `fsdp_dtensor`, their explicit parameter-name
mappings are rewritten onto the GPT keys before Torch DCP planning. The
checkpoint is read directly, and the weights and optimizer state are resharded
to the current TP/PP/EP/ETP/FSDP layout. No conversion tool is run, and the
GPT checkpoint on disk is never modified.

The reverse mismatch is an error: loading a checkpoint that was saved by a
hybrid run into a non-hybrid run raises a `RuntimeError` that directs you to the
hybrid training entrypoint.

#### Select the checkpoint semantics

When the hybrid run loads a GPT checkpoint, it must set
`--hybrid-layer-pattern` so checkpoint layers can be paired with hybrid layer
positions. Point either `--load` or `--pretrained-checkpoint` at the GPT
checkpoint root (see [Section 3](#3-how-to-train-a-model)).

`--finetune` is optional and retains its normal checkpoint-loading meaning; the
GPT-to-Hybrid translation does not select it on the user's behalf:

- Without `--finetune`, a direct `--load` resumes iteration, optimizer,
  scheduler, RNG, and rerun state according to the normal checkpoint and
  parallel-layout compatibility rules.
- With `--finetune`, iteration, scheduler, RNG, and rerun state restart fresh.
  Model weights still load, and translated optimizer state loads unless
  `--no-load-optim` is set.
- The existing `--pretrained-checkpoint` fallback uses finetuning semantics
  when the `--load` directory contains no checkpoint. Use `--load` directly
  when full resume semantics are desired.

By default the GPT run's **optimizer state is also translated and loaded** —
Adam moments and fp32 master params for the attention and MLP layers carry over,
enabling architecture-preserving continued training. Pass `--no-load-optim` to
skip this and start every layer's optimizer state fresh.

For `torch_dist`, loading optimizer state requires the GPT checkpoint to use a
model-space distributed-optimizer format (`fully_reshardable` or
`fully_sharded_model_space`, i.e. saved with
`--dist-ckpt-optim-fully-reshardable`). The bucket-space formats key optimizer
state by a flat buffer layout that the extra hybrid layers reshuffle, so the
run raises an error directing you to re-save the checkpoint or pass
`--no-load-optim`.

For Megatron FSDP, save and load with `--ckpt-format fsdp_dtensor`. The loader
retargets the explicit DTensor model keys and the model-parameter names used by
the distributed optimizer, so model weights and optimizer state can be
resharded across a different FSDP, TP, EP, or ETP layout during the automatic
GPT-to-Hybrid load. This path is for Megatron FSDP; Torch FSDP2's `torch_dcp`
format is not supported by this automatic translation.

Layers without a GPT counterpart (for example Mamba `M` positions) have no
optimizer state in the checkpoint; their moments start fresh, and the run prints
a warning naming how many layers are affected.

#### Supported patterns and key mapping

The main pattern (the part before any `/` MTP suffix, with `|` pipeline
separators ignored) may contain:

| Symbol | Source of weights |
|--------|-------------------|
| `*` | GPT `self_attention` sub-module of the paired layer |
| `-` or `E` | GPT `mlp` sub-module of the paired layer (MoE tensors also live under `mlp.*`) |
| `M` | No GPT source; the Mamba layer keeps its fresh initialization |

Parameters are paired by occurrence: the *i*-th `*` position takes GPT layer
*i*'s attention, and the *i*-th `-`/`E` position takes GPT layer *i*'s MLP.
Bracketed groups do not change the pairing: `[M*-][M*-]` loads like `M*-M*-`.
`decoder.final_norm` is loaded from GPT's `decoder.final_layernorm`, and
embedding and output weights are copied unchanged.

Because each GPT layer supplies exactly one attention and one MLP sub-module,
the loader rejects a pattern that:

- contains MTP layers (a `/...` suffix), which have no GPT source weights;
- uses a layer type it cannot translate, such as GDN (`G`) or DeepSeek Sparse
  Attention (`D`), whose weight layouts differ from GPT attention;
- mixes dense (`-`) and MoE (`E`) MLP positions in one pattern; or
- has an unequal or zero number of `*` and MLP positions.

The checkpoint's `num_layers` must equal the number of `*` positions in the
pattern; a mismatch is rejected.

<Warning>
Optimizer translation covers the Adam moments and fp32 master params. Pass
`--no-load-optim` for a weights-only load. Use `--finetune` when iteration,
scheduler, RNG, and rerun state should restart instead of resume.
</Warning>

### Option B: Convert offline with `gpt_hybrid_conversion.py`

#### Choose an architecture-preserving pattern

For a source checkpoint with *N* GPT layers:

- Use `*-` repeated *N* times for a dense GPT model.
- Use `*E` repeated *N* times for a GPT model whose MLP in every layer is MoE.

The converter maps parameters by occurrence, not merely by numeric layer index:

| Source parameter | Target parameter |
|------------------|------------------|
| Attention from GPT layer *i* | The *i*-th `*` layer |
| MLP or MoE from GPT layer *i* | The *i*-th `-` or `E` layer |
| Embedding and output weights | Copied without changing their model role |
| `decoder.final_layernorm` | Renamed to `decoder.final_norm` |

#### Check the prerequisites

The source must use one of these distributed-checkpoint formats:

- `torch_dist`
- `fsdp_dtensor`

Prefer a top-level checkpoint root containing
`latest_checkpointed_iteration.txt` as `--load-dir`. If `--load-dir` points
directly to a directory containing `metadata.json`, the converter writes a flat
target without a tracker file; the standard training entry point expects a
checkpoint root and tracker.

Run the converter from the repository root in a Megatron environment. A plain
`python` process is sufficient; `torchrun` and a GPU are not required. The tool
gathers full logical tensors on CPU, so the host must have enough memory for the
unsharded source and target model state dicts. Always use a target directory
that is different from the source directory.

<Warning>
This is a weights conversion, not a resumable full training-state conversion.
Sharded optimizer, RNG, rerun, and Transformer Engine `_extra_state` tensors are
not converted. Some non-tensor entries can remain in `common.pt`, but they do
not constitute a converted optimizer or RNG state. Start the converted model
with a fresh optimizer and RNG state.
</Warning>

#### Run the conversion

The following example converts a four-layer dense GPT model. Its equivalent
HybridModel has the eight-layer pattern `*-*-*-*-`:

```bash
uv run python tools/checkpoint/gpt_hybrid_conversion.py \
    --direction gpt-to-hybrid \
    --load-dir /path/to/gpt-checkpoints \
    --save-dir /path/to/hybrid-checkpoints \
    --hybrid-layer-pattern '*-*-*-*-' \
    --reset-iterations
```

Always quote the pattern because `*` and `|` have special meaning to a shell.
`--input-format auto` and `--output-format auto` are the defaults: the tool
detects the source backend and writes the same backend. `--reset-iterations`
resets the checkpoint iteration, consumed-sample counters, and cached
`train_iters` and `train_samples`; omit it when the new run must retain that
schedule metadata.

The number of `*` positions and the number of `-` or `E` positions must both
equal the source GPT layer count. The pattern validator rejects GDN, DSA, and
mixed dense/MoE layouts. When cached training arguments are present, the tool
also rejects interleaved MoE, experimental or linear attention, heterogeneous
block specifications, Multi-Latent Attention, and MTP checkpoints. That
source-feature validation is incomplete when `common.pt` has no cached `args`
or an older checkpoint lacks a field, so verify those features manually.

The conversion recognizes standard attention and MLP/MoE state-dict keys only.
Other layer-local tensors are omitted. The documented `hybrid_stack_spec` also
uses Transformer Engine's fused layernorm/linear layout; a local or otherwise
non-TE source layout requires a compatible custom Hybrid stack and key
conversion. Always perform the strict-load check described below.

Do not append an MTP `/...` suffix during conversion. The converter only maps
the main pattern before the first `/`, so it does not create MTP parameters.

When the source path is a checkpoint root with
`latest_checkpointed_iteration.txt`, the output contains an iteration directory
and a matching tracker file. The saved full-shape tensors can be resharded by a
later Megatron load for a different tensor, pipeline, expert, or FSDP layout.

## 3. How to Train a Model

### Update the training command

Start with the command that trained the GPT model and make these changes:

1. Replace `pretrain_gpt.py` with `pretrain_hybrid.py`.
2. Remove `--num-layers` and add the same ordered main-layer symbols used for
   conversion. Pipeline `|` separators may be added or moved. The command-line
   parser derives `num_layers` from the pattern.
3. Select the HybridModel stack specification with
   `--spec megatron.core.models.hybrid.hybrid_layer_specs hybrid_stack_spec`.
4. Point a checkpoint input at the pretrained weights and write new training
   checkpoints to a separate directory:
   - With **Option A (load-time translation)**, point
     `--load` directly at the *GPT* checkpoint for resume semantics, or use
     `--pretrained-checkpoint` for finetuning semantics. The optimizer state is
     loaded by default; add `--no-load-optim` only if you want a fresh
     optimizer. No offline conversion is needed, and `--finetune` is not
     required by the translation.
   - With **Option B (offline conversion)**, point `--pretrained-checkpoint` at
     the converted *hybrid* checkpoint. Set `--ckpt-format` to the converter's
     `torch_dist` or `fsdp_dtensor` output format.

A minimal Option A migration — loading the GPT checkpoint and its optimizer
state directly for architecture-preserving continued training — looks like this:

```diff
- torchrun --nproc_per_node=8 pretrain_gpt.py \
-     --num-layers 4 \
-     --load /path/to/gpt-checkpoints \
-     --save /path/to/gpt-checkpoints
+ torchrun --nproc_per_node=8 pretrain_hybrid.py \
+     --hybrid-layer-pattern '*-*-*-*-' \
+     --spec megatron.core.models.hybrid.hybrid_layer_specs hybrid_stack_spec \
+     --load /path/to/gpt-checkpoints \  # first launch; switch to the save directory later
+     --save /path/to/new-training-checkpoints
```

For Option B, point `--pretrained-checkpoint` at the converted hybrid
checkpoint instead.

Keep the existing architecture, optimizer, precision, data, and basic
TP/DP/EP/CP arguments unless this guide identifies a required change. Review
pattern-driven pipeline layout and GPT-specific dataset features separately.

<Warning>
`pretrain_hybrid.py` does not select `GPTFIMDataset` when `--fim-data` is set.
A GPT training workflow that uses fill-in-the-middle data needs a custom dataset
path or equivalent Hybrid entry-point support before migration.
</Warning>

With an empty `--load` directory, `--pretrained-checkpoint` loads the pretrained
weights with finetuning semantics: iteration starts at zero and RNG state is not
restored. For Option A the optimizer state is still warm-started unless
`--no-load-optim` is set (Option B always starts with a fresh optimizer). After
the job writes a checkpoint to `--load`, later launches resume the new
HybridModel training state normally.

### Train from scratch

To initialize every layer from scratch, use the same `pretrain_hybrid.py`,
`--hybrid-layer-pattern`, and `--spec` arguments, but omit
`--pretrained-checkpoint`. Point `--load` and `--save` at the new run directory
if later launches should resume it. Unlike checkpoint conversion, training from
scratch can use compatible layer families supported by the selected HybridModel
stack specification and can include an MTP suffix such as `M*M*/MM/MM`.
Pattern constraints still apply; for example, standard attention `*` and DSA
`D` cannot be used in the same model.

### Account for expanded layer indices

Any setting, mapping, or callback indexed by decoder layer must use HybridModel
indices. For the pattern `*E*E`, source layer 0 attention is Hybrid layer 0 and
its MoE is Hybrid layer 1; source layer 1 attention is Hybrid layer 2 and its
MoE is Hybrid layer 3. Expand attention-only lists with inactive entries for
the intervening MLP or MoE positions.

### Configure pipeline parallelism

For pipeline parallelism, add `|` separators without changing the ordered layer
symbols. For example, the converted pattern `*-*-*-*-` can be trained with two
pipeline segments as `*-*-|*-*-`. The number of pipe-delimited segments must be
divisible by `--pipeline-model-parallel-size`.

The pattern replaces conventional pipeline layout controls. Remove
`--num-layers-per-virtual-pipeline-stage`,
`--num-virtual-stages-per-pipeline-rank`, `--pipeline-model-parallel-layout`,
`--account-for-embedding-in-pipeline-split`, and
`--account-for-loss-in-pipeline-split`. When the pattern contains `|`, also
remove `--decoder-first-pipeline-num-layers` and
`--decoder-last-pipeline-num-layers`. Express virtual-pipeline segmentation
with additional pipe-delimited segments instead.

For Python-defined architectures, `HybridModelBuilder` accepts
`hybrid_layer_config_list` with `PipelineSplit` markers and a matching PP/VPP
topology. If a CLI entry point supplies the layer list after argument validation,
set `parser.set_defaults(is_hybrid_model=True)` in its extra argument provider so
validation allows uneven pipeline splits. Configure VPP explicitly with
`--num-virtual-stages-per-pipeline-rank`; do not infer it with
`--num-layers-per-virtual-pipeline-stage`. Core validates the markers against
the configured topology. GPT checkpoint translation still requires a pattern.

### Update custom providers and conversion mappings

For mHC training, Hybrid layers and the nested layers of Hybrid MTP stacks can
participate in Transformer Engine CUDA graphs. The wrapped layer determines the
applicable capture scope, while the wrapper supplies the expanded residual-stream
input and preserves mHC mixing across capture and replay. Full-iteration training
graphs use the existing training runner. See the
[mHC CUDA graph configuration](features/cuda_graph.md#mhc-training) for supported
scopes, static MoE requirements, and feature restrictions.

Custom providers and conversion mappings also need to account for these API and
state-dict differences:

- Build or register `HybridModel` instead of `GPTModel`.
- Supply a `hybrid_stack_spec` instead of a GPT transformer-layer spec.
- Set programmatic `num_layers` to the number of layer symbols in the main
  pattern; unlike the CLI path, a custom provider might not derive it.
- Map attention and MLP/MoE parameters to their separate Hybrid layer indices.
- Use `decoder.final_norm` in HybridModel mappings instead of
  `decoder.final_layernorm`.
- Expand per-layer settings such as attention-window schedules to the full
  HybridModel pattern.
- Update custom HybridStack layers to implement `forward_interface(hidden_states, aux_inputs)`
  and return `(hidden_states, LayerAuxOutputs())`. The
  [custom layer example](../../examples/custom_layer/README.md#migrating-existing-custom-layers)
  shows how to adapt an existing `forward` method.

### Update MTP calls

Pass shared inputs to the nested transformer layer or HybridStack through
`AuxInputs`. Pass MTP-specific inputs as keyword arguments to the block.

```python
from megatron.core.transformer.layer_interface import AuxInputs, RotaryInputs

layer_inputs = AuxInputs(
    attention_mask=attention_mask,
    rotary=RotaryInputs(pos_emb=rotary_pos_emb),
    padding_mask=padding_mask,
    packed_seq_params=packed_seq_params,
)
hidden_states = mtp(
    hidden_states,
    layer_inputs,
    input_ids=input_ids,
    position_ids=position_ids,
    embedding=self.embedding,
    mtp_input_mask=mtp_input_mask,
)
```

To shift precomputed embeddings, pass `decoder_input=embeddings` in place of
`input_ids`, `position_ids`, and `embedding`.

The block advances tokens and masks for each depth and calls
`layer(hidden_states, decoder_input, layer_inputs)` with the prepared embedding.
Both MTP calls return a tensor. Only the nested layer uses `forward_interface`.

Callers that previously used `prepare_cp_layout` should use `prepare_inputs`.
It returns the aligned hidden states, layer inputs, and separate keyword
arguments for the MTP block and `process_mtp_loss`. Supply the embedding
callable directly to the block when using token IDs.

### Validate before scaling up

Before starting a long run:

- Load the converted checkpoint strictly and confirm that no model keys or
  tensor shapes are missing or unexpected.
- For a `*-` or `*E` migration, compare logits on a fixed batch against the
  source GPT model within the expected precision tolerance.
- Run a few training iterations and inspect the loss, gradient norms, and
  parameter counts by layer.
- Save and reload one new checkpoint to confirm that the new optimizer and RNG
  state resume correctly.
