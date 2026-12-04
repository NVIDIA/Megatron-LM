# Native Nemotron local experts

The FlashInfer grouped GEMM backend selects the native kernel when the installed
package exposes `refit_nemotron_mxfp8_weights`. If the symbol is missing, Megatron
uses the existing FlashInfer path. The refit API is targeted for an upcoming
FlashInfer release ([#10411](https://github.com/flashinfer-ai/flashinfer/pull/10411)).

Use `inference_grouped_gemm_backend='flashinfer'`, MXFP8 parameter storage,
TP1/EP4, NVLS, 512 experts, top-k 10, non-gated squared ReLU with tanh clamp 16,
and expert dimensions `(768, 4096)` (Nano) or `(1536, 7168)` (Super).
The FlashInfer native API accepts BF16 hidden states on GB300/SM103 and writes
FP32 local contributions directly into the NVLS reduce-scatter buffer.

After checkpoint loading, each expert retains a writable view of its canonical
MXFP8 weights. After a refit, Megatron repacks those values into the buffers
used by the captured graphs. Both canonical and packed weights stay resident.

Each layer owns a plan for each gathered input capacity and execution stream.
Warm up each bucket on its capture stream before capturing it. Plans and packed
weights must remain alive until their graphs are destroyed; calls and graph
replays sharing a plan must be serialized. No private FlashInfer workspace
rebinding is used. This costs more workspace than the research harness that
shared scratch across layers, so measure full-model peak memory for deployment.

The bucket capacity is the actual gathered tensor row count (normally rank-local
graph capacity times EP). ID `-1` masks padding and its routing probability is
zeroed. The native staging kernel still quantizes the complete bucket; this
integration does not optimize padded-row quantization or enable TRT-LLM row bounds.

Super checkpoints carrying `logit_expert_bias` and `logit_qb_bin_bounds` also
require the separate logit-space routing change
[Megatron-LM #8933](https://github.com/NVIDIA/Megatron-LM/pull/8933).
That checkpoint dependency is not included in this native-expert integration.
Do not bypass checkpoint integrity checks to load those tensors on main.

Validation:

```bash
python -m torch.distributed.run --nproc-per-node=1 -m pytest \
  tests/unit_tests/inference/test_flashinfer_nemotron.py
python -m torch.distributed.run --nproc-per-node=1 -m pytest \
  tests/unit_tests/determinism/kernels/test_moe_kernels.py \
  -k nemotron_local_experts
```

The GPU tests cover both expert shapes against an independent quantized PyTorch reference,
repeated CUDA graph execution, changed routing and padded rows. Host tests also check
the fallback when the installed wheel lacks the refit API.
