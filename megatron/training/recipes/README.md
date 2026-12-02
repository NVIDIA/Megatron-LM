# Shared native recipe helpers

Model-specific recipes can import these helpers without importing the standalone
Megatron-Bridge training package. They construct ordinary MLM configs; they do not
initialize globals, build a tokenizer/model, or finalize the recipe.

```python
import torch

from megatron.core.transformer import TransformerConfig
from megatron.training.config import TokenizerConfig
from megatron.training.models import GPTModelConfig
from megatron.training.recipes.common import _pretrain_common

model = GPTModelConfig(
    transformer=TransformerConfig(
        num_layers=2,
        hidden_size=128,
        num_attention_heads=4,
        bf16=True,
        params_dtype=torch.bfloat16,
    ),
    vocab_size=32000,
    seq_length=4096,
)
cfg = _pretrain_common(
    model,
    seq_length=2048,
    tokenizer=TokenizerConfig(tokenizer_type="NullTokenizer", vocab_size=32000),
    output_dir="runs/example",
)
cfg.train.train_iters = 10000
cfg.validate()  # Optional, read-only; runtime initialization owns finalize().
```

This example configures mock data, not a model-specific training recipe. The
config-only runner is tracked separately in #9625; these helpers do not add an
entrypoint or change existing training defaults.

## Differences from Bridge

| Bridge recipe setting | Native MLM setting |
|---|---|
| `_pretrain_common()` followed by assigning a model provider | `_pretrain_common(model)` with a native builder-backed model config |
| `cfg.dataset` | `cfg.data.dataset` and `cfg.data.dataloader` |
| `dataset.seq_length` | `data.dataset.sequence_length` (content length) |
| Provider `seq_length` used as training length | Model `seq_length` is positional capacity; execution width is `model.transformer.max_seq_length_per_sample`, derived from data when unset |
| `skip_getting_attention_mask_from_dataset=True` | `data.dataset.create_attention_mask=False` |
| Separate mixed-precision and communication-overlap configs | Model precision and TP overlap under `model.transformer`; optimizer overlap under `optimizer` |
| DDP copies of distributed-optimizer and parameter-gather policy | Set `optimizer.use_distributed_optimizer` / `overlap_param_gather`; container finalization derives DDP copies |
| `use_tokenizer_vocab_size` | Native tokenizer/model vocabulary resolution; the helper does not eagerly build a tokenizer or overwrite an explicit model vocabulary |

Set model precision in the model-specific recipe. The optimizer factories retain
Bridge's `precision` argument, but the native container derives optimizer precision
from the model at finalization. The helper retains the supplied model/tokenizer by
reference and creates fresh remaining sections for each call.

Dataset type is deliberately unresolved in the helper. Adding a real blend before
finalization selects `GPTDataset`; leaving it absent selects `MockGPTDataset`.
For inline prefixes, weight/prefix pairs, a text blend file or per-split JSON:

```python
from megatron.training.recipes.utils.dataset_utils import get_blend_fields_from_data_paths

dataset = cfg.data.dataset
dataset.blend, dataset.blend_per_split, dataset.split = get_blend_fields_from_data_paths(
    data_paths=["3", "/datasets/a", "1", "/datasets/b"],
)
```

The CLI and recipes share the same parser. A global source takes precedence over
per-split sources, as before. Explicit `mock=True` ignores source paths, matching
Bridge recipes. Switching from mock to real data also requires an appropriate
tokenizer; a `NullTokenizer` is only a placeholder for mock-token training.

## Optimizer and scheduler helpers

`utils.optimizer_utils` provides distributed Adam with cosine annealing for either
iteration- or sample-based training, and distributed Muon with cosine annealing.
Sample-based recipes must set `train.train_iters=None` and set `train.train_samples`.
Iteration counts are converted to sample counts by the existing container.

The following source defaults are adapted to native MLM validation:

- Constant weight decay follows `optimizer.weight_decay`, rather than hard-coding
  scheduler endpoints of `0.033` next to an optimizer value of `0.1`. Explicit
  nonconstant endpoints remain available in the Adam iteration helper.
- Muon uses `optimizer="muon"` and distributed optimizer policy, not the deprecated
  `dist_muon` spelling. Its decay horizon follows `train_iters` by default instead
  of equaling its warmup duration. An omitted minimum LR uses zero.
- Omitted sample warmup means zero samples, not `None`.

## Not included yet

Bridge's SQuAD/HF packing, DPO, Energon, VLM and PEFT presets require additional
data builders or training features not on MLM main. They are not replaced with
mock-data stand-ins here. This PR also does not introduce a new `env_vars` config,
recipe registry/naming system, or precision/overlap abstraction. Launch environment
setup stays with the launcher and existing native determinism helpers.
