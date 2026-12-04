# Native Nemotron local experts

`inference_flashinfer_nemotron=True` (CLI `--inference-flashinfer-nemotron`)
selects FlashInfer's experimental native local-expert API. It requires the
`flashinfer-python==0.7.7rc1` wheel or a later release exposing that API.
Megatron's default inference dependency pins still select 0.7.6; install the RC
explicitly in the validation environment. No FlashInfer source checkout is needed.
The CuTe kernels compile during warmup, as with other JIT FlashInfer backends.

Use `inference_grouped_gemm_backend='flashinfer'`, MXFP8 parameter storage,
TP1/EP4, NVLS, 512 experts, top-k 10, non-gated squared ReLU with tanh clamp 16,
and expert dimensions `(768, 4096)` (Nano) or `(1536, 7168)` (Super).
The FlashInfer native API accepts BF16 hidden states on GB300/SM103 and writes
FP32 local contributions directly into the NVLS reduce-scatter buffer.

Weights are packed once after checkpoint loading. The stock VLM loader performs
canonical MXFP8 conversion for this opt-in, matching the GPT loader. After
packing, canonical expert storage is released; its descriptors retain only
metadata and must not be read as weights. The RC requires packed weights to
remain immutable while plans live, so live refit is rejected. Rebuild the model
and CUDA graphs to change weights.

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
that fixed-weight descriptors reject refit. Batch invariance is not claimed.
