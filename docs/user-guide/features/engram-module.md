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
the module. The following example uses the default DeepSeek variant. Supply the path to a
tokenizer map prepared for this tokenizer, seed and layer set.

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

Other variant selections use the same constructor and module boundary. The Qwen adaptation
uses raw token IDs, EOS-aware hashing and Qwen PLE projections. The DeepSeek V4.1 adaptation
uses the DeepSeek tokenizer map and a gated projection without a short convolution. With
that adaptation, call `self.engram(hidden_states, input_ids, add_to_hidden_states=True)`
for its FP32 residual addition and single final cast. Model-specific settings and weight
conversion belong with the selected adaptation.

To import pretrained DeepSeek V4.1 weights, follow the [Engram checkpoint guide](deepseek-v41-engram-weights.md).
