# Inkling 2 Mini

`Inkling2LoopForConditionalGeneration` checkpoints use the existing Inkling2
builder and Core HybridModel. The decoder executes a prelude once, the configured
core a fixed number of times with shared weights, and a coda once. Later passes
restart from the prelude and receive messages from the preceding pass through
four low-rank controllers per core block. An empty coda is supported.

```python
from megatron.bridge import AutoBridge

bridge = AutoBridge.from_hf_pretrained("thinkingmachines/Inkling-2-Mini")
config = bridge.get_model_config()
models = bridge.get_model(config, wrap_with_ddp=False)
```

Mini needs Transformers 5.24 or newer within the project's supported range.
The lock selects 5.24.1. Both native loop fields and the release `loop_config`
round-trip; native `layer_types` and release `local_layer_ids`, when both present,
must agree. Controllers and queries retain their checkpoint names. Cross-pass
queries and gain/forget projections remain FP32, including an explicitly BF16
weight export. Controller down projections use the model parameter dtype; the
normalized input pair is cast to that dtype before the down projection, while
the gate projection and output mixture run in FP32.

The core bounds must be aligned to whole AttnRes blocks, start after block zero,
and lie within the decoder. One pass retains all checkpoint tensors but freezes
the inactive controllers and message queries so overlapping DDP reduction does
not wait for gradients that cannot occur. Change the fixed pass count before
building the model.

Full recomputation supports uniform groups within each segment and block mode
counted by executed layer visits. Saved-activation distribution copies the state
before Core can reshape its storage, preserving the reusable prelude. Frozen-base
controller training receives a differentiable checkpoint input. Selective MoE
recomputation uses Core's per-call replay argument.

Routing replay requires externally supplied `[runs, tokens, topk]` indices for
each MoE layer: one run outside the core and one per pass inside it. Set targets
before each microbatch. Each checkpoint captures its own visit's slice. Core's
standard `RECORD` mode is rejected because it retains only the last visit.

Unsupported configurations fail explicitly: pipeline/context parallelism,
variable pass counts, Megatron KV-cache inference, FP8/FP4 execution, top-k 1
routing, non-sigmoid routing, nonzero attention dropout, or disabled V/AttnRes
value normalization. Core's sigmoid top-k 1 weights are unnormalized, unlike
native Mini. Existing Inkling2 restrictions also apply. FLOPs estimates count
executed attention/MoE visits and later-pass controller products; they are
estimates of matrix and attention work, excluding elementwise normalization
and mixing costs.

Tests under `tests/unit_tests/bridge/inkling/` distinguish config/controller
checks from real CUDA builder, native HF, checkpoint and recomputation checks.
Execution comparisons keep strict FP32 tolerances when launched with
`NVIDIA_TF32_OVERRIDE=0`, which must be set before CUDA initialization because
Transformer Engine otherwise uses TF32 independently of PyTorch's flag. Default
TF32 runs compare every output/gradient tensor using a 1% relative L2 bound;
zero reference tensors and checkpoint conversions still require exact agreement.
BF16 checks use native HF BF16 and FP32 with the same quantized weights, separate
expert choices from rounding with routing bias, and bound logits and every
parameter gradient against FP32 (2% logits, 10% per-gradient tensor, 3% aggregate
gradients, and at most twice native BF16's aggregate/logit error). The per-tensor
bound accounts for dynamic-convolution gradient sensitivity also present in HF. TP=2 checks exact conversion, evaluation without
SP, and training gradients with SP, which Core MoE requires for TP training.

Run the single-GPU suite with:

```bash
NVIDIA_TF32_OVERRIDE=0 torchrun --standalone --nproc-per-node=1 -m pytest -q \
  tests/unit_tests/bridge/inkling \
  --ignore=tests/unit_tests/bridge/inkling/test_inkling2_loop_parallel.py
```

Run `test_inkling2_loop_parallel.py` separately with `--nproc-per-node=2`.
Numerical acceptance covers the text decoder; image-conditioned numerics and
large-model training are not covered here.

The port does not add an external PEFT adapter integration. Its frozen-base
coverage checks the trainable controller path affected by reentrant checkpointing.

Mini support is adapted from
[Megatron-Bridge #7149](https://github.com/NVIDIA-NeMo/Megatron-Bridge/pull/7149),
revision `9881ba7165616907b072dc0147fb81b9e4e9772d`, under Apache-2.0.
