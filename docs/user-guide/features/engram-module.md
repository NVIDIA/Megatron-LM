{/*
   Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
   NVIDIA CORPORATION and its licensors retain all intellectual property
   and proprietary rights in and to this software, related documentation
   and any modifications thereto. Any use, reproduction, disclosure or
   distribution of this software and related documentation without an express
   license agreement from NVIDIA CORPORATION is strictly prohibited.
*/}

# Use Engram in a decoder layer

Register an `Engram` submodule on each decoder layer that needs n-gram memory.
The module accepts raw token IDs and hidden states. It hashes token windows, fetches
trainable table rows and fuses the retrieved memory with the hidden states. Each model
chooses its numerical conventions through `EngramConfig.variant`.

Use the host's transformer configuration and `ProcessGroupCollection` when constructing
the module. The default `deepseek` variant follows the DeepSeek Engram paper reference.
Supply a tokenizer map prepared for this tokenizer, seed and layer set.

```bash
python tools/engram/generate_tokenizer_map.py --tokenizer "$TOKENIZER" \
    --pad-token-id "$PAD_ID" --hash-seed 0 --layer-ids 2 --output tokenizer-map.json
```

```python
from megatron.core.models.engram import Engram, EngramConfig

memory = EngramConfig(
    variant="deepseek", layer_ids=(2,), global_vocab_sizes=(129280, 129280),
    max_ngram_order=3, num_hash_heads=8, memory_dim=1280, kernel_size=4,
    hash_seed=0, boundary_token_id=pad_id, tokenizer_map_path="tokenizer-map.json",
)
self.engram = Engram(host_config, memory, layer_number=2, pg_collection=groups)
```

In the host's forward pass, pass integer IDs shaped `[batch, sequence]` and hidden states
shaped `[sequence, batch, streams * hidden_size]`. For the default DeepSeek fusion, add
the returned update once, before attention or the multi-stream read gate.

```python
hidden_states = hidden_states + self.engram(hidden_states, input_ids)
```

The loss on the updated states backpropagates through the fusion, input states and all
trainable table rows. The distributed lookup routes row gradients back to the rank that
owns each row. Pass the host's raw IDs to every pipeline stage containing an Engram layer.

To check a standalone pick on two GPUs, run the functional test from the repository root.
It compares the residual output, gradients and an optimizer update against an unsharded
Engram with the same weights.

```bash
torchrun --standalone --nproc-per-node=2 -m tests.functional_tests.test_cases.common.engram_ep
```

To capture Engram inside your own CUDA graph, set `cuda_graph_lookup=True` on `EngramConfig`.
Warm up forward and backward on every row-group rank using that rank's capture shape.
Keep the input and table storage addresses fixed and copy new tokens into the input before
replay. Optimizers can update tables in place. If table storage moves, reinitialize the
transport and recapture the graph. See [Full-iteration CUDA graphs](engram.md#full-iteration-cuda-graphs).

The Qwen PLE variant hashes raw token IDs, resets its hash windows at EOS and uses
Qwen's projection and normalization conventions. See [Use the Qwen PLE module](qwen-ple.md).

The DeepSeek V4.1 variant uses the same tokenizer map and a gated projection.
Call `self.engram(hidden_states, input_ids, add_to_hidden_states=True)` to add
the residual in FP32 with a single final cast.

To import pretrained DeepSeek V4.1 weights, follow the [Engram checkpoint guide](deepseek-v41-engram-weights.md).
