{/*
   Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
   NVIDIA CORPORATION and its licensors retain all intellectual property
   and proprietary rights in and to this software, related documentation
   and any modifications thereto. Any use, reproduction, disclosure or
   distribution of this software and related documentation without an express
   license agreement from NVIDIA CORPORATION is strictly prohibited.
*/}

# Import DeepSeek V4.1 Engram weights

Use `tools/engram/convert_deepseek_v41.py` to import the Engram parameters for selected
decoder layers. It reads indexed DeepSeek Hugging Face safetensors or a native DeepSeek V4.1
Megatron `torch_dist` training checkpoint. It writes one directory per selected layer. The
host model's checkpoint workflow handles the remaining decoder and optimizer parameters.

## Convert the released Flash checkpoint

Point `HF_MODEL` at a snapshot containing `config.json`, `model.safetensors.index.json`,
the tokenizer files and the weight shards that hold the selected Engram layers. The Flash
checkpoint places Engram on **source layers 1 and 14**, corresponding to **Megatron layers 2
and 15**. The configuration for all Engram layers determines the prime row counts, even when
converting just the second layer. Run the following from the repository root.

```bash
python tools/engram/convert_deepseek_v41.py \
  --checkpoint "$HF_MODEL" --layer-indices 1 14 --output "$ENGRAM_WEIGHTS"
python tools/engram/generate_tokenizer_map.py --tokenizer "$HF_MODEL" \
  --layer-ids 2 15 --max-ngram-order 4 --hash-seed -10007 --pad-token-id 2 \
  --output "$ENGRAM_WEIGHTS/tokenizer-map.json"
```

HF stores one table per layer in consecutive head order. In the released Flash weights the
table uses E4M3 values with one E8M0 scale per row and 32 columns. The `wkv` matrix uses
one E8M0 scale per 32 by 32 block. The converter applies the scales in FP32, stores the
result in BF16, and flattens the two gate vectors in stream-major order. Floating-point
weights in a dequantized snapshot keep their source dtype. This imports training weights;
the release's inference runtime also quantizes projection activations at execution time.
Use PyTorch and safetensors versions with E4M3 and E8M0 support for the released FP8 files.
[Released configuration](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json)
· [Weight index](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/model.safetensors.index.json)

Budget about **184 GiB of output disk per Flash Engram layer**. HF weights are read in row
chunks; `--chunk-rows` sets an upper bound. Each completed layer directory contains
`bundle.json` and safetensors chunks. On interruption, resume by selecting the layers whose
output directories have not been published yet. Conversion leaves completed directories intact.

## Load on each training rank

Use the **same source tokenizer** to generate the map. Flash has 99,092 compressed IDs and
raw pad ID 2. Its hash RNG uses the zero-based source layer number. With Megatron's one-based
numbering, `hash_seed=-10007` reproduces the released hash multipliers.

The host configuration for Flash uses hidden size 5120, four residual streams, and
`layernorm_epsilon=1e-20`. At each selected layer, build the module with the host's process
groups and load it before constructing the optimizer or starting training.

```python
import os
from pathlib import Path
from megatron.core.models.engram import Engram, EngramConfig
from tools.engram.convert_deepseek_v41 import load_into_engram

weights = Path(os.environ["ENGRAM_WEIGHTS"])
memory = EngramConfig(
    variant="deepseek_v41", layer_ids=(2, 15),
    global_vocab_sizes=(16000000, 16000000, 16000000), max_ngram_order=4,
    num_hash_heads=8, memory_dim=2048, kernel_size=1,
    boundary_token_id=2, hash_seed=-10007,
    tokenizer_map_path=str(weights / "tokenizer-map.json"),
)
engram = Engram(host_config, memory, layer_number=15, pg_collection=groups)
load_into_engram(engram, weights / "layer_14")
hidden_states = engram(hidden_states, input_ids, add_to_hidden_states=True)
```

Every rank loads the replicated projection and gate weights, plus only its local row interval
of each head. The loader checks the layer, table sizes, hash configuration, gate epsilon and
local parameter shapes before copying. A converted module can subsequently be saved with the
host's normal Megatron checkpoint writer.

## Convert a native Megatron training checkpoint

For a DeepSeek V4.1 checkpoint produced by the HybridStack implementation in #7224, point
`--checkpoint` at the trusted iteration directory containing `.metadata` and the
`.distcp` files. Supply the corresponding DeepSeek model configuration. The same
zero-based source layer numbers apply.

```bash
python tools/engram/convert_deepseek_v41.py --source-format torch-dist \
  --checkpoint "$MCORE_CHECKPOINT/iter_0001000" --config "$HF_MODEL/config.json" \
  --layer-indices 14 --output "$ENGRAM_WEIGHTS"
```

Each native logical decoder layer has two physical HybridStack sublayers. For source layer
14 the tool reads the fused table and the three dense tensors under
`decoder.layers.28.engram`. It checks the source's saved hash-head primes, reconstructs
the requested logical rows from the recorded writer offsets, and keeps BF16 or FP32
training weights. Host memory must accommodate deserializing a complete input storage
chunk as well as a conversion chunk. The resulting layer directory uses the same loader as
the HF conversion. [Native V4.1 model and checkpoint layout](https://github.com/NVIDIA/Megatron-LM/pull/7224)
