{/*
   Copyright (c) 2022-2026, NVIDIA CORPORATION. All rights reserved.
   NVIDIA CORPORATION and its licensors retain all intellectual property
   and proprietary rights in and to this software, related documentation
   and any modifications thereto. Any use, reproduction, disclosure or
   distribution of this software and related documentation without an express
   license agreement from NVIDIA CORPORATION is strictly prohibited.
*/}

# models package

Megatron Core provides model implementations for BERT, T5, and autoregressive language models.
For new autoregressive models, use `HybridModel`, which lets you specify the order of
attention, state-space, and feed-forward layers. `GPTModel` is deprecated and receives
only critical bug fixes. For existing models and checkpoints, see
[Migrate from GPTModel to HybridModel](../../user-guide/hybrid-model-migration.md).

## Subpackages

- [models.gpt package](models.gpt.md)
- [models.t5 package](models.t5.md)
- [models.bert package](models.bert.md)

