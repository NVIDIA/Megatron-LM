# SFT and Energon datasets

Put dataset settings in `cfg.data.dataset` and loader settings in MLM's native
`cfg.data.dataloader`. These builders do not require a separate Megatron Bridge
installation or change the existing GPT/SFT/Varlen config hierarchy.

These builders implement `megatron.training.datasets.base.CustomDatasetConfig`,
which you can also implement for your own data pipeline. Training supplies the
required CP/SP alignment; each implementation validates existing artifacts and
finalizes its own preparation settings. Bridge-specific packing stays in this package.

- `GPTSFTDatasetConfig` reads local JSONL or Hugging Face text/chat data and can
  prepare offline packed Parquet. Use the native `single` or `cyclic` loader.
  `megatron.bridge.models.common.recipes.common._sft_common()` provides an editable SQuAD
  template; supply your model and tokenizer.
- `DirectHFSFTDatasetConfig` reads Hugging Face SFT data directly, including
  multimodal conversations with an application-provided collator.
- `EnergonDatasetConfig` reads WebDataset tar shards through an application
  task encoder. Select `DataloaderConfig(dataloader_type="external")`.
  Worker counts come from that loader config and batch size from `cfg.train`.
  Training and evaluation use the same microbatch size; use `validation.eval_iters`
  rather than full-validation mode for its streaming validation loader.

For offline SFT, `seq_length` is the content limit and
`offline_packing_specs.packed_sequence_size` is the output pack width. The run
container uses the output width for model execution. Supplied packed artifacts
must already have the declared CP/SP-compatible per-sequence alignment.
Use `do_test=False` with offline packing: this builder's separate test split
is unpacked and must be evaluated in an unpacked run.
Native TP transport uses fixed-width microbatch rows. In-collator in-batch packing
is not supported by the native loaders; use offline packing or global-batch packing
with a sequence packing scheduler instead.

The cyclic loader uses the prepared dataset's actual epoch length. Consumed-sample
resume preserves its sample order; incomplete distributed microbatches are dropped.
Model-specific recipes/encoders are separate follow-ups.

For direct builder use, pass `DatasetBuildContext` with the runtime tokenizer,
loader config, and microbatch size. You can inject a VLM collator through
`DirectHFSFTDatasetBuilder(..., collate_impl=...)` or
`EnergonDatasetBuilder(..., collate_fn=...)`. Custom Energon task-encoder configs
implement `build_task_encoder`; this port has no built-in model collator registrations.

HF data requires `datasets`, `transformers`, and Pillow; packed Parquet requires
PyArrow; Energon requires `megatron-energon`. No package dependencies are changed.

Source: [Megatron Bridge](https://github.com/NVIDIA-NeMo/Megatron-Bridge/tree/c0d0e9aed1c15cbcf44d53eca6ba6c5d0dec2a0c/src/megatron/bridge/data).
Copied files retain their source and license notices.
