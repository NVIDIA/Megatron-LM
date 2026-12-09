# Shared dataset pipelines

This package ports Megatron Bridge's model-agnostic dataset builders, processing,
collation, packing, and sampling utilities into Megatron-LM. It includes text SFT,
preference/DPO data, HF multimodal data, Energon, and MIMO data utilities. GPT
pretraining and FIM reuse Megatron Core's existing datasets.

Dataset settings live in `cfg.data.dataset`; loader settings live in MLM's native
`cfg.data.dataloader`. Bridge has no dataloader config subclass. SFT source,
preprocessing and packing settings remain here. Worker counts, prefetching,
worker start methods and sampler selection are owned by MLM. Packing/sampler
compatibility is checked by `DataConfig.validate()` without changing the config.

`megatron.training.recipes.sft._sft_common()` supplies an editable, argument-free
SQuAD SFT template. Model-specific recipes must set the model and tokenizer.
The native dataset provider can dispatch these builders, and the native loader
collates one microbatch at a time. Bridge's global-batch sampler and subsequent
microbatch splitting are not ported. The SFT template uses the native cyclic
sampler and fixed-width offline packs. Variable-width PP requires Core's
dynamic-shape communication and a compatible batch path. Core's online
global-batch packing scheduler is separate and remains supported by the data
interfaces. Existing indexed GPT/FIM/SFT/Varlen selection is unchanged.

Native SFT and Varlen now use separate configs derived from
`OnlineTokenizedDatasetConfig`, not `GPTDatasetConfig`. Core keeps indexed GPT/FIM
options; the online-tokenized base carries padding topology. Bridge's builder
configs remain independent of this indexed/blended-data hierarchy. All families
share the same `DataConfig` and native `DataloaderConfig`.

For Bridge configs, `sequence_length` describes the content length before offline
packing, and `output_sequence_length` describes the emitted row/pack width.
The run container and token accounting use the output width, so selecting a
larger offline pack does not increase the content truncation limit.

This remains a preparatory port, not end-to-end model recipe validation. Model-specific
forward steps (VLM/MIMO/DPO), distributed packing integration and automatic external
loader-state checkpoint/resume integration remain follow-up work. DPO's unused
global-batch loader helper is omitted; native loading is rejected until a
pair-aware loader is integrated. Unused loader-state
path fields are not copied into the native loader config.

For direct use, construct a builder with its dataset config and call
`builder.build(DatasetBuildContext(...))`. Model-specific processors, collators,
task encoders, and recipes are not included. Supply a runtime collator through
`DirectHFSFTDatasetBuilder(..., collate_impl=...)`,
`MockVLMSFTDatasetBuilder(..., collate_impl=...)`, or
`EnergonDatasetBuilder(..., collate_fn=...)` with `HFEnergonTaskEncoderConfig`.
Custom Energon task-encoder configs can instead implement `build_task_encoder`.
There are no built-in model collator registrations in this port.

Direct-HF SFT uses the prepared split length with the native cyclic loader, so
reshuffling and consumed-sample resume follow dataset epochs. The single loader
keeps the requested schedule length, repeating examples as needed. A `None`
sample request selects the complete split (including native full validation);
zero disables it. Use the native dataset-owned `build_datasets(context)` path or
pass the native loader config in `DatasetBuildContext.dataloader` when calling
the builder directly. Cyclic sampling drops incomplete distributed microbatches
and requires at least one complete microbatch across DP ranks. Checkpoints made
with the previous schedule-sized cyclic dataset retain their consumed count,
but their future sample order changes when the corrected epoch length is used.

Energon builders receive the native loader config and the run's microbatch size
through `DatasetBuildContext` rather than storing them in the dataset config.

The HF pipelines require `datasets`, `transformers`, and Pillow. Packed Parquet
data requires PyArrow; Energon pipelines require `megatron-energon`. These are
available in MLM's development environment; this port does not change package
dependencies or require a separate Megatron Bridge installation.

Source: [Megatron Bridge at c0d0e9aed](https://github.com/NVIDIA-NeMo/Megatron-Bridge/tree/c0d0e9aed1c15cbcf44d53eca6ba6c5d0dec2a0c/src/megatron/bridge/data).
Copied files retain their source and license notices.
