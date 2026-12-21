# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Bridge-local DeepSeek-V4.1 text model components.

``ops`` and ``engram_hash`` hold the tensor arithmetic and hash constants without any Megatron
import; ``attention`` and ``engram`` wrap them in plain PyTorch modules; ``layers`` and ``model``
compose those as custom layers of Megatron Core's ``HybridModel``. Import the model and its
layers from their modules: this package does not import them, so the arithmetic stays importable
without Megatron Core.
"""
