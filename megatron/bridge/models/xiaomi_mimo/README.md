# xiaomi-mimo V2.6 Flash RL text backbone

Early, unoptimized support for
[`XiaomiMiMo/MiMo-V2.6-Flash-RL`](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/tree/9ab15d2b55a7c40b0886b26ca22ef3b52f1d9f92).
In Megatron-LM, `xiaomi-mimo` names this Xiaomi model family.
Megatron MiMo is the multimodal training framework under `megatron/core/models/mimo`.

This implementation uses `HybridModel` and the shared Hybrid Builder with
`XiaomiMiMoModelConfig`. Model-specific computation stays in this directory.

The selected scope is the language backbone with BSHD and packed THD training. Vision, audio, MTP/speculative
decoding, cached generation, virtual pipeline parallelism,
FP8/FP4 training, CUDA graphs, and communication-overlap tuning are not included.
Checkpoint quantization is decoded on import; export produces ordinary floating
point HF weights, without the source quantization declaration.

## Attention and parallelism

The attention block composes existing TE column/row projections, partial RoPE,
and cuDNN FusedAttention. It preserves asymmetric Q/K and V dimensions, the
per-layer global/sliding attention schedule, separate RoPE bases, and value
scaling. SWA uses TE `softmax_type="learnable"`; the sink values are frozen to
match the native model constructor. A zero sink value still contributes to the
softmax denominator. No new attention kernel is introduced.

Global attention uses P2P CP; sliding/sink attention uses all-to-all CP. For the
released head counts, TP must divide 4, and TP × CP must divide 8. Thus TP1/CP8,
TP2/CP4, and TP4/CP2 are valid geometries. TP2/CP8 is rejected. The sequence
length must divide into `2 * CP` chunks for zigzag CP. PP stages split complete
attention/FFN pairs and must divide the number of decoder blocks. Expert TP is
initially 1; EP uses the standard all-to-all dispatcher and grouped experts.

`estimate_flops` counts the custom projections and attention, including
backward. Sliding attention uses an upper bound for the number of attended
pairs; elementwise RoPE, softmax, and value scaling are omitted. Use the
model's estimator for this architecture; the legacy config-only training
throughput estimator assumes standard attention and is not xiaomi-mimo-specific.

## Conversion

```python
import torch
from megatron.bridge import AutoBridge

bridge = AutoBridge.from_hf_pretrained(
    "/cluster/checkpoints/MiMo-V2.6-Flash-RL",
    trust_remote_code=True,
    text_only=True,
)
config = bridge.get_model_config()
config.transformer.tensor_model_parallel_size = 2
config.transformer.pipeline_model_parallel_size = 2
config.transformer.context_parallel_size = 2
config.transformer.expert_model_parallel_size = 4
config.transformer.sequence_parallel = True
models = bridge.get_model(config, wrap_with_ddp=False)
bridge.save_hf_pretrained(models, "/cluster/outputs/xiaomi-mimo-bf16", weight_dtype=torch.bfloat16)
bridge.save_megatron_model(models, "/cluster/outputs/xiaomi-mimo-megatron")
```

Run this collectively on the configured ranks. Plan storage before conversion:
the complete source bundle occupies 177.74 GB, including auxiliary assets;
the text backbone's BF16 tensor payload is 617.56 GB. `full_validate.py`
computes the expected export size from tensor
headers before writing. `MBRIDGE_STATE_CACHE_SMALL_TENSORS=0` avoids retaining
the many packed expert tensors in the source reader's small-tensor cache.

The source combines MXFP4 experts with FP8 dense/attention weights. FP8 fused
QKV is stored as source-TP-interleaved shards, each with its own padded block
scale grid. The index's `metadata.tp_size` is required. Import first decodes
each source shard, restores HF Q/K/V concatenation, then applies the destination
TP grouping. Export restores the native HF concatenation. The independent
conversion tests cover row order, partial scale blocks, and MXFP4 nibble order.

Routing-correction biases stay FP32 during export and reload, including when
bulk weights are exported as BF16. The exported remote model definitions declare
that precision requirement to the HF loader. Rounding these biases can collapse
nearby values and change expert selection; the proxy includes a regression case
with bias values near 12. The model's attention and routing formulas are unchanged.

## Repeatable validation

Use a supported GPU environment with Megatron-LM's dependencies installed.
The tested runtime is Torch 2.14.0a0 NVIDIA 26.09, TE 2.20.2+44f31bbe,
cuDNN 9.26, Transformers 5.23.0, Accelerate 1.16.0, and GB200. This is a tested combination,
not a minimum-version guarantee. Force the intended backend:

```bash
export NVTE_FLASH_ATTN=0 NVTE_FUSED_ATTN=1 NVTE_UNFUSED_ATTN=0
export NVTE_ALLOW_NONDETERMINISTIC_ALGO=1
python megatron/bridge/models/xiaomi_mimo/validate.py prepare /cluster/inputs/xiaomi-mimo-proxy
torchrun --standalone --nproc-per-node=4 megatron/bridge/models/xiaomi_mimo/validate.py \
  compare /cluster/inputs/xiaomi-mimo-proxy --tp 2 --cp 2
```

`prepare` downloads only pinned source/config files and creates an explicitly
initialized 56.6 MB proxy. It retains the actual head dimensions, GQA ratios,
RoPE, attention window/sinks, and dense/MoE alternation. The validator checks
exact weight round-trip, native HF logits, aggregate parameter gradients,
finite updates, and a short fixed-batch BSHD training run. Use `--export`,
`--checkpoint`, and `--load-checkpoint` to exercise saved artifacts in a fresh
process. Use `--fsdp` for M-FSDP v2 export and forward validation; that mode
does not claim backward or optimizer coverage.

The HF reference receives explicit causal/SWA masks through its supported
mask-dictionary interface because its published mask-helper call is
incompatible with Transformers 5.23. Its router requires eval mode; Megatron
runs in training mode with zero dropout so TE CP saves backward intermediates.
The validator restores the sink's declared frozen status after HF loading.
Numerical tolerances are 1% aggregate logit relative L2 and 5% aggregate
gradient relative L2. Small sparse-expert gradients can have larger individual
relative errors, including discontinuities when BF16 rounding changes routing.

The proxy has passed exact GPU export and reference logits with TP, PP, EP,
CP8, TP2/CP2, combined TP2/PP2/CP2/EP2, and M-FSDP v2. Gradients and short
training checks pass for the 5D cases. The two attention kernel tests compare
forward/dQ/dK/dV with torch and perform bit-exact replay under stream contention.
Two additional short-sequence cases check the sink denominator analytically.
These replay results do not establish deterministic-mode support for TE sinks.

Observed proxy results (sequence length 256, BF16, 102 exported tensors):

| Layout | Exact GPU export | Maximum logit relative L2 across CP ranks | Aggregate gradient relative L2 |
| --- | --- | --- | --- |
| Single GPU | Pass | 0.005663 | 0.007204 |
| TP2 / CP2 | Pass | 0.006466 | 0.008555 |
| CP8 | Pass | 0.006563 | 0.006819 |
| TP2 / PP2 / CP2 / EP2 | Pass | 0.006466 | 0.008555 |
| M-FSDP v2, DP4 | Pass | 0.005663 | Not tested |
| Fresh HF/native checkpoint reload | Pass | 0.005050 | 0.009762 |

PP2 and TP2/EP2 also passed separately. The fixed-batch baseline loss decreased
from 6.26266 to 6.05155 over three updates. These are correctness checks, not
performance or convergence measurements. TP2/CP8 is unsupported by the chosen
all-to-all CP geometry; TP2/CP4 and TP4/CP2 are mathematically valid but untested.

After the proxy passes, use `full_validate.py` on cluster storage. Its `stage`
command checks aggregate source size and space before downloading the pinned
release. Launch `megatron` collectively on eight GPUs with TP2/PP2/CP2/EP4;
then run `reference` in a fresh process on four GPUs with enough aggregate
memory for the BF16 text backbone. The HF device-map loader requires
`accelerate` in that environment:

```bash
python megatron/bridge/models/xiaomi_mimo/full_validate.py stage /cluster/inputs/xiaomi-mimo-full
# Supply the torchrun rendezvous arguments appropriate for the allocation.
torchrun --nproc-per-node=8 megatron/bridge/models/xiaomi_mimo/full_validate.py \
  megatron /cluster/inputs/xiaomi-mimo-full --output /cluster/outputs/xiaomi-mimo-full-check
python megatron/bridge/models/xiaomi_mimo/full_validate.py \
  reference /cluster/outputs/xiaomi-mimo-full-check/hf --output /cluster/outputs/xiaomi-mimo-full-check
```

This comparison uses the native HF implementation loaded from the plain BF16
export. It checks computation with the imported weights; the source-quantization
transforms have separate independent tests. It does not compare against a
native MXFP4 inference backend. The full-model training measurements are in the Phase 2 section below.

The full-checkpoint comparison fails the current 1% logit relative-L2
gate (the initial run used a 3% gate) after preserving the original FP32 routing biases. The final captured run
has error 0.188248, cosine similarity 0.982175, and top-token agreement 1.0.
These statistics use FP64 reductions on one 256-token input. Removing CP and
then TP does not eliminate the discrepancy.

The same-weight FP32 reference provides context for that failure: Megatron BF16
differs from it by 0.168106 relative L2, while native HF BF16 differs by 0.186089.
Replaying all 48 attention and 48 FFN blocks on identical captured inputs gives
maximum errors of 0.003429 and 0.008519 respectively. Matching the single-cast
RMSNorm arithmetic reduces the maximum FFN error to 0.003235. These results
support accumulated BF16 sensitivity, rather than a large local block error.
They do not make the end-to-end check pass. The logit check retains its 1% threshold. The router-replay and layer-level
comparisons below quantify the remaining difference.

For localization, add `--capture-layers` to both full-validation commands.
The reference diagnostic replays native blocks on the captured Megatron inputs
and compares full native BF16 computation with FP32 computation using the same
loaded weights. Precision variants are explicitly diagnostic and do not change
the ordinary reference check or its threshold. `--skip-export` avoids rewriting
weights when repeating the Megatron forward against an existing export.

## HF router replay validation

`router_validate.py` captures each native HF MoE gate's selected expert IDs and
FP32 mixing weights, along with the unmodified HF logits. Pass that capture to
`full_validate.py --router-reference` to run both ordinary and replayed Megatron
forwards from the same loaded weights. Only validation hooks replace routing;
attention, normalization, expert execution, dispatch, and residual additions
remain Megatron computations. This is a forward-only diagnostic, not router
or backward correctness coverage.

```bash
python -m megatron.bridge.models.xiaomi_mimo.router_validate capture \
  --path /cluster/inputs/xiaomi-mimo-hf --output /cluster/outputs/router-check \
  --tokens /cluster/inputs/tokens.pt
# Supply the allocation's multi-node torchrun arguments.
torchrun --nproc-per-node=8 megatron/bridge/models/xiaomi_mimo/full_validate.py \
  megatron /cluster/inputs/xiaomi-mimo-hf --output /cluster/outputs/router-check \
  --router-reference /cluster/outputs/router-check --skip-export \
  --tp 2 --pp 2 --cp 2 --ep 4
python -m megatron.bridge.models.xiaomi_mimo.router_validate compare \
  --output /cluster/outputs/router-check --cp 2
```

The diagnostic currently requires one sequence, one microbatch, DP1, and the
supported static CP/TP layouts. It checks token identity, unique expert IDs,
per-rank tensor shapes/dtypes, and complete coverage of every MoE layer and
sequence position. It stitches CP logits and computes aggregate relative L2
with FP64 reductions, using a 1% threshold. Ordinary and replayed results are
reported separately. Routing disagreements recorded during replay describe
what Megatron would have selected before the replacement. Run the proxy with
`compare --require-pass` before staging the full checkpoint.

Observed router replay results (BF16, one 256-token sequence, FP64 reductions):

| Model | Ordinary relative L2 | HF IDs + weights replay relative L2 | Replay below 1% |
| --- | --- | --- | --- |
| Proxy, TP2/PP2/CP2/EP2 | 0.006294835 | 0.005765927 | Yes |
| Full, TP2/PP2/CP2/EP4 | 0.187722889 | 0.013269542 | No |

Full-model replay covers all 47 MoE layers and reduces maximum absolute logit
error from 15.15625 to 1.8125. Cosine similarity is 0.999912 and top-token
agreement is 1.0. Ordinary expert sets differ from HF on 49.19% of layer/token
pairs. Holding HF IDs and weights fixed removes most of the discrepancy, but
the remaining 1.327% relative L2 still fails the 1% threshold. This result does
not establish full-model numerical acceptance or backward correctness.

## Proxy component diagnosis

Run the proxy-only diagnostic on one GPU to isolate arithmetic from distributed
execution. It checks exact exported weights, holds HF expert IDs and mixing
weights fixed, compares components on identical inputs, and temporarily replaces
selected arithmetic inside the diagnostic process.

```bash
torchrun --standalone --nproc-per-node=1 \
  megatron/bridge/models/xiaomi_mimo/proxy_diagnose.py /cluster/inputs/proxy-v4 \
  --output /cluster/outputs/proxy-components
```

The four-block proxy with 256 tokens gave these relative-L2 percentages. Blocks
are numbered from 1. Local attention uses identical normalized inputs; local
FFN uses identical residual inputs. The block-output column includes propagated
differences from preceding blocks.

| Block | Local attention branch | Local FFN branch | Cumulative block output |
| --- | --- | --- | --- |
| 1, global attention + dense FFN | 0.343% | 0.000% | 0.453% |
| 2, sliding window + MoE | 0.220% | 0.377% | 0.361% |
| 3, sliding window + MoE | 0.212% | 0.368% | 0.381% |
| 4, sliding window + MoE | 0.196% | 0.373% | 0.409% |

All Q/K/V projections, RoPE outputs, scaled values, and output projections agree
exactly on identical inputs. The first global-attention core differs from HF by
0.270%; against independent FP32 math, TE differs by 0.190% and HF by 0.216%.
Sliding-window core comparisons also remain at BF16 rounding scale, including
tokens past the window boundary.

The local MoE differences are reproduced exactly by routing-weight placement:
Megatron multiplies before the down projection and rounds the activation to
BF16, while HF multiplies after the down projection. Independent formulas match
each implementation bit for bit; evaluating both formulas in FP32 reduces their
relative difference to 3.9e-7--4.4e-7. After residual addition, these local MoE
differences are only 0.038%--0.061%. The largest raw branch difference on the
full trajectory is block 4's FFN, 0.891%, which includes propagated input error.

End-to-end replayed logit error is 0.506% on one GPU. Substituting HF attention
arithmetic reduces it to 0.378%; additionally substituting HF FFN arithmetic
gives 0.0948%; additionally substituting HF normalization gives bit-for-bit
identical logits. Both native HF BF16 and Megatron BF16 differ from the same
fixed-route FP32 reference by about 0.565%. A separate nonunit normalization
weight probe confirms the expected distinction between TE's single BF16 cast
and HF's cast before multiplying the normalization weight.

These checks explain the observed proxy discrepancy through arithmetic and
rounding. They are forward-only, single-GPU evidence on this input and do not
resolve the full-model 1.327% replay result or replace distributed validation.
The ordinary implementation continues to use TE attention and Core experts.

## Basic pretraining recipe

The recipe is **early, unoptimized** and uses synthetic BSHD data. Its defaults
reproduce the proxy check. Supply the converted proxy checkpoint and matching
HF config, then launch on eight GPUs:

```bash
export XIAOMI_MIMO_HF_PATH=/cluster/inputs/xiaomi-mimo-hf
export XIAOMI_MIMO_CHECKPOINT=/cluster/inputs/xiaomi-mimo-megatron
export XIAOMI_MIMO_RUN_DIR=/cluster/outputs/xiaomi-mimo-training
torchrun --nproc-per-node=8 examples/bridge/recipes/run_recipe.py \
  --recipe megatron.bridge.models.xiaomi_mimo.recipe:pretrain_config
```

For a 20-step verification, use the shared Step 4 runner from the
[model-support skill](https://github.com/NVIDIA/Megatron-LM/pull/10446).
Set `SKILL_SCRIPTS` to its `skills/mbridge-model-support/scripts` directory and
run these commands with TensorBoard installed. The 2 GB save budget below is
for the four-layer proxy.

```bash
torchrun --standalone --nproc-per-node=8 "$SKILL_SCRIPTS/verify_training.py" run \
  --recipe megatron.bridge.models.xiaomi_mimo.recipe:pretrain_config \
  --checkpoint "$XIAOMI_MIMO_CHECKPOINT" --output "$XIAOMI_MIMO_RUN_DIR" \
  --steps 20 --global-batch-size 8 --checkpoint-budget-gb 2 \
  --initial-loss-min 5.738325 --initial-loss-max 6.738325 scheduler.lr_decay_iters=20
python "$SKILL_SCRIPTS/verify_training.py" check --output "$XIAOMI_MIMO_RUN_DIR"
```

The verification requires every iteration, finite positive gradient norms, no NaN
or skipped iterations, the expected consumed-sample count, successful checkpoint
loading and saving, and final checkpoint metadata and nonempty shards. For the
random proxy with synthetic data, initial loss must be within 0.5 of `ln(512)`
and no loss may exceed 1.2 times the initial loss. These are basic smoke-test
bounds, not convergence criteria or defaults for a pretrained full model.

The recipe defaults to TP2/PP2/CP2/EP2, ETP1, BF16, sequence length 256, and
five iterations. The 20-step verification used the overrides above on eight
GB200 GPUs with global batch size 8, microbatch size 1, and learning rate 1e-5.
It loaded the native proxy checkpoint and passed all result checks:

| Measurement | Result |
| --- | --- |
| Initial loss | 6.273857, near `ln(512) = 6.238325` |
| Final loss | 6.140996 |
| Loss range | 6.140996--6.285186 |
| Gradient norm range | 0.835--1.174, all finite |
| Skipped / NaN iterations | 0 / 0 |
| Completed optimizer steps | 20 |
| Saved checkpoint | Iteration 20, 397,647,244 bytes |

Both node processes exited successfully. The run used normal Megatron routing
and TE fused attention, with no reference-arithmetic substitutions. This
establishes basic checkpoint-loaded training on the proxy, not full-model
training or convergence. A source checkout must have the native
dataset helpers built in its runtime environment before launching this recipe.
For full-size pretraining, increase PP/EP in the recipe and size the allocation
for parameters, gradients, and optimizer state. Replace the synthetic dataset
and tokenizer together and tune the remaining settings.

## Phase 2: packed and context-parallel training

Phase 2 adds THD attention through the existing packed RoPE and TE interfaces.
The selected scope remains the text backbone in BF16, with static zigzag CP,
ETP=1, and no MTP, dynamic CP, low-precision training, graphs, or EP overlap.
SWA/sink layers use all-to-all CP; global layers use ring P2P. Consequently,
TP must divide the four global KV heads, and `TP*CP` must divide the eight
SWA KV heads: TP=1 permits CP=8, while TP=2 permits
CP=4. This is a configuration limit, not a claim that every combination has
completed training verification.

The isolated four-layer proxy comparisons use two unequal sequences (192 and
320 positions), right padding, prompt masks, window-boundary crossings, every
trainable gradient, and one diagnostic AdamW step. TP/PP/EP are one; CP gradients
are summed explicitly. Native distributed SFT remains a separate check.

| Comparison against BSHD CP=1 | Native logit relative L2 | Native aggregate gradient relative L2 | Fixed-ID logit relative L2 | Fixed-ID aggregate gradient relative L2 |
| --- | --- | --- | --- | --- |
| BSHD CP=4 | 0.6083% | 0.7995% | 0.5034% | 0.5711% |
| THD CP=1 | 0.4664% | 0.6130% | 0.4194% | 0.5119% |
| THD CP=4 | 0.6134% | 0.9037% | 0.5003% | 0.5610% |

Direct THD CP=1 versus CP=4 gives 0.6334% logit and 0.8864% aggregate
gradient difference. BSHD versus THD at CP=4 gives 0.6415% and 0.8995%.
All native logit and aggregate-gradient comparisons are below 1%.

Native per-expert gradient differences can reach 32–59% when BF16 rounding
changes expert selection. The diagnostic fixes only expert IDs and recomputes
mixture weights from current logits, retaining router gradients. Its largest
per-parameter gradient differences are 1.15–1.35%. Replacing probabilities with
detached HF outputs would invalidate this backward check. All production runs
retain native routing. The fixed-ID BSHD CP=1 baseline is bitwise identical
to native BSHD CP=1 for logits, all 72 gradients, and updated parameters.
Native comparisons change expert selection for 2–10 of 502 valid tokens per
MoE layer; every fixed-ID comparison uses identical expert IDs.
Changing the first packed example leaves the second
example's logits bitwise unchanged at CP=4.

Independent FP32 attention math further isolates the numerical effects. SWA
with sinks is bitwise identical between CP=1 and CP=4 for outputs and Q/K/V
gradients, in both layouts. Global attention differs by at most 0.420% between
CP sizes; its errors against FP32 are at most 0.300% for CP=1 and 0.382% for CP=4.
These tests support a rounding explanation for the observed layout differences;
they do not promise bitwise equality for the complete MoE model.

The measured runtime is PyTorch `2.14.0a0+b2c75dd062.nv26.09`, TE
`2.19.0+5e52befd`, and NCCL `2.31.2` on GB200. Use
`NVTE_BATCH_MHA_P2P_COMM=1` in this runtime: unbatched ring P2P completed model
computation but hung in NCCL communicator finalization. The stacks match the
[NCCL finalization issue](https://github.com/NVIDIA/nccl/issues/2490). Setting
`TORCH_NCCL_USE_COMM_NONBLOCKING=1` instead caused an all-to-all runtime error and
is not the tested workaround. Fused-attention settings remain
`NVTE_FLASH_ATTN=0 NVTE_FUSED_ATTN=1 NVTE_UNFUSED_ATTN=0
NVTE_ALLOW_NONDETERMINISTIC_ALGO=1`.

### Early, unoptimized SFT recipe

`sft_recipe.sft_config` is the native 131072-token THD recipe, initially sized
for 64 GPUs with TP1/PP4/CP8/EP16 and full activation recomputation. It uses global
valid-token loss normalization with summed gradient collectives. The recipe
keeps all 152576 source vocabulary rows although the tokenizer has 151675 entries.
It preserves 2496 source-frozen FP32 sink values (39 SWA layers × 64 heads)
and FP32 router correction-bias buffers; the remaining text-model parameters train.
There is no vision encoder or n-gram module in this selected text-only scope.
Performance is unqualified. Full-model training completed eight steps; its
checkpoint save failed on a storage quota, so full-model resume remains unverified.

`prepare_sft.py` consumes raw
[CoderForge-Preview](https://huggingface.co/datasets/togethercomputer/CoderForge-Preview)
parquet, preserving tool structure and recording selection, source revision,
trajectory IDs, truncation, real tokens, and supervised-token counts. The
model-owned tokenizer preserves native rendered text while supervising assistant
messages, including reasoning and tool calls; system, user, tool replies, and
padding are excluded from targets. Do not reuse the dataset's Qwen-tokenized
subset for xiaomi-mimo.

The bounded verification sample uses revision
`060fca96cf723b2ebab3181e9e59fafd273df3cb`, raw `filtered_reward1` shard 0/224,
and deterministic longest-raw-message-first selection. Its eight packs contain
131057–131072 real tokens and 27447–43149 supervised tokens each. The longest
individual example is 96751 tokens. This is 128k packed SFT, not a claim of a
single 128k example or full-dataset convergence.

Prepare data on the training cluster with the staged xiaomi-mimo tokenizer:

```bash
python -m megatron.bridge.models.xiaomi_mimo.prepare_sft \
  --parquet "$RAW_CODERFORGE_PARQUET" \
  --source-revision 060fca96cf723b2ebab3181e9e59fafd273df3cb \
  --tokenizer "$XIAOMI_MIMO_HF_PATH" --output "$PREPARED_DATA" \
  --sequence-length 131072 --alignment 16 --packs 8 --longest-first
export XIAOMI_MIMO_SFT_DATA="$PREPARED_DATA/train.jsonl"
export XIAOMI_MIMO_TOKENIZER_PATH="$XIAOMI_MIMO_HF_PATH"
export XIAOMI_MIMO_TOKENIZER_METADATA="$PREPARED_DATA/tokenizer-metadata.json"
# Set XIAOMI_MIMO_RUN_DIR to a fresh cluster output directory.
torchrun --nnodes=16 --nproc-per-node=4 --node-rank="$NODE_RANK" \
  --rdzv-backend=c10d --rdzv-endpoint="$MASTER_ADDR:29500" \
  --rdzv-id="$RUN_ID" examples/bridge/recipes/run_recipe.py \
  --recipe megatron.bridge.models.xiaomi_mimo.sft_recipe:sft_config
```

For normal resume, set `XIAOMI_MIMO_RESUME` to the native checkpoint directory and keep
the same final training horizon, scheduler and data stream. Use the [model-support skill](https://github.com/NVIDIA/Megatron-LM/pull/10446)
runner `$SKILL_SCRIPTS/verify_resume.py` for the recorded
control/interrupted/resumed comparison; `train.exit_interval=4` stops the
interrupted arm without shortening its eight-step LR horizon. Native proxy
verification used CP4/EP4/PP1, sequence length 8192, global batch one, and full
activation recomputation. All eight control steps and four resumed steps passed;
continuation batch hashes and optimizer/scheduler counters matched exactly.
Maximum resumed loss difference was 0.0001011 (0.000856%), and gradient-norm
relative difference was 0.009743%, with no skipped or nonfinite steps. This
proxy result does not substitute for full-model 128k verification.

The full-model run used TP1/PP4/CP8/EP16 on 64 GB200 GPUs, physical pack width
131072, microbatch one, global batch eight, full recomputation, and the same
eight-step LR horizon described above. Every rank recorded all eight optimizer
steps and 32 packed microbatches. All 2048 batch records have input shape
`[1, 131072]`; losses and gradient norms were finite, with no skipped steps.
Loss decreased from 0.47277769 to 0.08205470 on the repeated verification sample.
The final checkpoint write failed because an enforced user quota was exhausted
although the filesystem still had free space. The partial output has no completion
metadata and cannot establish save/load correctness. Full-model resume has not
run. Budget all simultaneously retained checkpoints against effective quotas
before retrying.

| Phase 2 check | Status |
| --- | --- |
| Proxy CP=1 versus CP=4, BSHD and THD | Passed numerical checks; differences investigated above |
| Proxy BSHD versus THD, CP=1 and CP=4 | Passed numerical checks; packed isolation bitwise exact |
| Proxy native training and fresh-process resume | Passed; maximum relative loss difference 0.000856% |
| Full-model 128k THD training, CP8/EP16/PP4 | Eight optimizer steps completed successfully |
| Full-model checkpoint save | Failed: storage quota; incomplete checkpoint |
| Full-model fresh-process resume | Untested pending storage capacity |
