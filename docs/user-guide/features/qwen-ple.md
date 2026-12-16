{/*
   Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
   NVIDIA CORPORATION and its licensors retain all intellectual property
   and proprietary rights in and to this software, related documentation
   and any modifications thereto. Any use, reproduction, disclosure or
   distribution of this software and related documentation without an express
   license agreement from NVIDIA CORPORATION is strictly prohibited.
*/}

# Use the Qwen PLE module in a decoder

Engram supplies the hashed embedding tables, gated projections and causal convolution used by
Qwen PLE. To add it to an existing decoder, register one Engram submodule per selected layer.
Give it the host's transformer config and process groups. Run it on the incoming residual
before attention or the multi-stream read gate. Token IDs have shape `[batch, sequence]`;
the residual has shape `[sequence, batch, streams * hidden_size]`. The host adds the
returned update once. The optional HybridModel integration wires this call and carries IDs across
pipeline stages. A custom decoder must supply its own IDs on every stage that hosts PLE.

The following example exercises the module on one GPU with small tables and random weights.

```python
import torch

from megatron.core.models.engram import Engram, EngramConfig
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.transformer_config import TransformerConfig

torch.manual_seed(1234)
host = TransformerConfig(
    num_layers=2, hidden_size=32, num_attention_heads=4, use_cpu_initialization=True
)
memory = EngramConfig(
    variant="qwen", layer_ids=(2,), global_vocab_sizes=(127, 127),
    max_ngram_order=3, num_hash_heads=2, memory_dim=16, kernel_size=4,
    hash_seed=1234, boundary_token_id=1, unigram_vocab_size=128,
)
single_rank = ProcessGroupCollection(tp=None, ep=None, expt_dp=None, cp=None)
ple = Engram(host, memory, layer_number=2, pg_collection=single_rank).cuda()
ids = torch.tensor([[7, 9, 7, 9, 1, 11, 13, 11]], device="cuda")
hidden = torch.randn(8, 1, 32, device="cuda", requires_grad=True)
out = hidden + ple(hidden, ids)
out.square().mean().backward()
assert hidden.grad.isfinite().all()
assert all(p.grad is not None and p.grad.isfinite().all() for p in ple.parameters())
```

For **Qwen3.8-Flash-Next**, the PLE weights are in decoder layer 2 (HF weight prefix
`model.layers.1.ple`). The hidden width is 2560, with four residual streams. Each order has
eight 160-wide heads, so `memory_dim` is **1280 per order**. Use table bases
`(20_000_000, 20_000_000)`, orders 2 and 3, kernel size 4, EOS 248044, unigram vocabulary
248320 and **hash seed 1234**. The hash seed determines which trained rows a token window
reads. Pass these values explicitly when reusing weights. [Model configuration](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/de4b8e4d43b917e7706784d8bb445c9af86a3540/config.json)

EOS resets the hash windows. The short convolution still reads across document boundaries.
The example covers full-sequence training on unpadded token streams. HF's left-padding
convolution mask would also have to be implemented by an integration that consumes
left-padded sequences. BF16 embedding gradients on repeatedly accessed rows can differ
in their last bits because the canonical per-head and HF fused layouts sum repeats in
different orders.

## Import the PLE weights

With the Qwen conversion tool installed, run this from the Megatron checkout.

```bash
python tools/engram/convert_qwen_ple.py --hf-checkpoint "$HF_CHECKPOINT" \
    --hf-layer-indices 1 --output "$PLE_BUNDLES"
```

The converter reads the checkpoint index and the model's PLE layer order. The released
128 `ngram_embedding.shard_N.weight` tensors are consecutive row ranges of the fused table
and must be assembled in numerical order. Allow about 95.4 GiB of host memory for the BF16
output tables of this layer, plus the current input shard and dense weights.

Load the file before creating the optimizer. Each rank memory-maps the same file and
copies its own rows. Conversion reads `text_config` or the top-level HF configuration.
If fields are absent, supply `--unigram-vocab-size` and `--eos-token-id`. The HF seed
defaults to 1234. Use `--hash-seed` for a different missing seed. Set the training flag
`--engram-hash-seed` to match. Reconvert unversioned bundles from their source checkpoint.

```python
from tools.engram.convert_qwen_ple import load_bundle_into_engram

load_bundle_into_engram(ple, bundle_dir / "ple_layer_0_hf1.pt")
```

The bundle covers the selected PLE layer. The host's checkpoint workflow owns the rest of
the model and its optimizer state.
