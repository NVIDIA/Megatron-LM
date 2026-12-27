# Verify the training examples before timing

## Pretraining

Use the model's representative training length and real indexed GPT data for
text. Supply a real blend to `_pretrain_common()` and verify the resolved
dataset and a sampled batch. The template can silently select mock data if
the blend is missing. Check tokenizer revision, vocabulary, EOD policy, sample
indices, next-token labels and loss denominator. Use the target modality and
processor for multimodal pretraining. Confirm random initialization of every
layer and that no stale checkpoint is auto-resumed. Keep data order reproducible.

## Text SFT

Use the [Bridge GPT SFT builder](../../../megatron/bridge/data/builders/gpt_sft.py).
Reject `megatron.training.datasets.sft_dataset.SFTDatasetConfig` for SFT. Inspect
the fully qualified config and the instantiated builder. A class name alone
is ambiguous. The shared `_sft_common()` can supply SQuAD prompt-completion
defaults. Replace the entire dataset config, including its preprocessing.

Use [Bridge's CoderForge preset](../../../megatron/bridge/data/sources/hf.py)
by default for agentic text. It selects `togethercomputer/CoderForge-Preview`,
`trajectories`, `SWE_Rebench`. Pin the revision and record the selected files,
filters, row order and seed. Keep messages, tool definitions, tool calls,
arguments and results structured through the adapter and model chat template.
For other chat data, check its adapter against the same masking contract.

For static zigzag CP, adapt the dataset portion of the
[Qwen3.5 recipe](../../../megatron/bridge/models/qwen/qwen35/recipes/gb200/qwen35.py).
Set `length` to the target context, `cp` to the selected CP size and `revision`
to the pinned data commit. Keep model, dataset and packed lengths in sync.

```python
from megatron.bridge.data.builders.gpt_sft import GPTSFTDatasetConfig
from megatron.bridge.data.packing.config import PackedSequenceSpecs
from megatron.bridge.data.sft_processing import ChatSFTPreprocessingConfig
from megatron.bridge.data.sources.hf import HFDatasetSourceConfig, resolve_hf_dataset_source

source = HFDatasetSourceConfig(dataset_name="coderforge", load_kwargs={"revision": revision})
cfg.data.dataset = GPTSFTDatasetConfig(
    seq_length=length,
    hf_dataset=resolve_hf_dataset_source(source),
    preprocessing=ChatSFTPreprocessingConfig(loss_mode="assistant"),
    enable_offline_packing=True,
    offline_packing_specs=PackedSequenceSpecs(
        packed_sequence_size=length,
        pad_seq_to_mult=2 * cp,
    ),
    do_validation=False,
    do_test=False,
)
```

This example uses training data only. Disable evaluation for that benchmark
or supply a separate held-out split. Align each segment for CP without
padding every conversation to the full context length.

Match the released tokenizer, special tokens, template options, checkpoint
vocabulary rows and native padded vocabulary. Preserve all pretrained rows.
Prepare and inspect a bounded real subset once before scaling. Use a fresh
materialization and packing location when the dataset, tokenizer, template,
preprocessing, length, alignment or packing policy changes.

## Prove what contributes to loss

1. Select real conversations including a long one. Add a regression case with
   a system message, a user quoting an assistant delimiter, an assistant
   tool-call-only turn, a tool returning a compiler error, and an assistant
   explaining the same error and fixing the code. Check the actual rendered
   tokens against the release template, including tools and turn endings.
2. Independently mark expected assistant spans in the complete render using
   role boundaries and the model's generation rules. Compare token by token
   with [Bridge's assistant mask](../../../megatron/bridge/data/conversation_processing.py).
   Supervise assistant-generated calls and answers, including generated stop
   tokens as appropriate. Mask system and user text, tool schemas, tool results,
   injected headers and padding. The compiler error is context in the tool
   response and a target when quoted by the assistant. String matching cannot
   distinguish these cases. Check reasoning-token policy against the template.
3. Inspect the actual collated batch through the forward step. At prediction
   position `i` the target and its mask must both correspond to token `i+1`.
   Verify the shift occurs exactly once and no prediction crosses examples.
   Unpack THD rows and restore CP order. Compare IDs, positions, labels,
   supervised counts and masks with the independent examples. Check true and
   padded cumulative sequence offsets separately. Perturb an earlier example
   and verify a later one's outputs are unchanged.
4. Reject leakage, empty supervision after truncation, lost assistant turns
   from preprocessing or mismatched denominators. For native global token
   normalization use `calculate_per_token_loss=True` and
   `ddp.average_in_collective=False`. Compare loss and gradients against the
   sum over valid targets divided by their global count. Fix and recheck the
   template or adapter before launching a benchmark.

## Multimodal SFT

Use a [Bridge Energon dataset and task encoder](../../../megatron/bridge/data/builders/energon.py)
for vision-language models, with Nemotron Image Training v3 by default. For
other modalities select a compatible Bridge pipeline and real media. Verify
processor revision, media expansion and positions, attention and loss masks,
packed sample isolation and iterator continuation. Perturb the first sample's
media at fixed shape. Check later outputs and state resets. Record media
identities and external loader state in the resume comparison alongside text
hashes. Inspect gradients for trainable modules and the declared freeze policy.
A text-only run qualifies only the language path. Report missing modality
or layout support explicitly.
