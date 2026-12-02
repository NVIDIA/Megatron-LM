# Shared dataset pipelines

This package ports Megatron Bridge's model-agnostic dataset builders, processing,
collation, packing, and sampling utilities into Megatron-LM. It includes text SFT,
preference/DPO data, HF multimodal data, Energon, and MIMO data utilities. GPT
pretraining and FIM reuse Megatron Core's existing datasets.

This is a preparatory port: existing MLM dataset selection is unchanged. Native
recipe integration, training-loop dataloader setup, and automatic loader-state
checkpoint/resume integration are follow-up work. The loader-state config fields
are retained from Bridge, but are not yet consumed by MLM checkpointing.

For direct use, construct a builder with its dataset config and call
`builder.build(DatasetBuildContext(...))`. Model-specific processors, collators,
task encoders, and recipes are not included. Supply a runtime collator through
`DirectHFSFTDatasetBuilder(..., collate_impl=...)`,
`MockVLMSFTDatasetBuilder(..., collate_impl=...)`, or
`EnergonDatasetBuilder(..., collate_fn=...)` with `HFEnergonTaskEncoderConfig`.
Custom Energon task-encoder configs can instead implement `build_task_encoder`.
There are no built-in model collator registrations in this port.

The HF pipelines require `datasets`, `transformers`, and Pillow. Packed Parquet
data requires PyArrow; Energon pipelines require `megatron-energon`. These are
available in MLM's development environment; this port does not change package
dependencies or require a separate Megatron Bridge installation.

Source: [Megatron Bridge at c0d0e9aed](https://github.com/NVIDIA-NeMo/Megatron-Bridge/tree/c0d0e9aed1c15cbcf44d53eca6ba6c5d0dec2a0c/src/megatron/bridge/data).
Copied files retain their source and license notices.
