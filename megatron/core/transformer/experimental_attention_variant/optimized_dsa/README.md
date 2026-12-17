# Experimental packed DSA

Select this hybrid stack explicitly for training with absorbed MLA.

```sh
--spec megatron.core.transformer.experimental_attention_variant.optimized_dsa.layer_specs optimized_dsa_stack_spec
```

The spec replaces only the DSA self-attention, core attention and indexer
classes. It inherits parameter creation, sharding, checkpointing and CP
communication from MCore. The default hybrid spec does not import this package.

## Numerical contract

For KPool, the spec selects the GLM5Next scoring profile. Use ReLU scoring
and BF16 weight projection output to reproduce the target profile. The gate
softmax runs in FP32, then probabilities and weighted keys round to the key
dtype. Head weights receive the head-count scale in FP32. The dimension
scale follows QK multiplication, before ReLU and the weighted head reduction.
This order can change pool membership relative to the default MCore profile.
Compare with the same profile when measuring the kernels.

Packed CP follows the upstream zigzag contract. Supply the same local rows
to the indexer and absorbed MLA. The layer does no additional redistribution.
Score windows require matching Q/K document boundaries and complete coverage.
Unrecognized layouts use full score windows and per-row masks.

## Dispatch and fallbacks

- The tiled scorer targets SM100, TF32 enabled, BF16 Q/K, batch one, 32
  indexer heads of width 128 and 16,384 pools. Direct token selection uses
  four-token pools, top-2048 and a causal tail. Other shapes use chunked
  scoring. Returning scores keeps compression and scoring differentiable.
- The optional CUDA selector builds on first use with NVCC, Ninja and CUB.
  Without a toolchain or during first-use graph capture, selection falls
  back to PyTorch top-k with Triton token expansion.
- The packed RoPE path preserves eager BF16 product rounding. It requires
  supported THD metadata, TP1 and a 64-channel positional slice. Explicit
  MLA RoPE fusion uses the existing fused rounding convention.
- Absorbed query and value projections write token-major outputs. Unsupported
  projection layouts retain the einsum fallback.

## Tests

Run the following scopes with the Megatron distributed unit test runner
on eight GPUs. SM100 exercises the specialized kernels.

- `tests/unit_tests/transformer/experimental_attention_variant/optimized_dsa/`
- `tests/unit_tests/transformer/experimental_attention_variant/test_kpool_contract.py`
- `tests/unit_tests/determinism/kernels/test_optimized_dsa.py`
