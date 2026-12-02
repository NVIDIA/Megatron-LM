# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Mamba2 mixer, context-parallel transforms and state-space duality kernels.

The mixer owns its projections and checkpoint mappings. The SSD kernels scan
chunks of the input and propagate state across chunk boundaries. The cuDNN
frontend adapter implements the cuDNN training backend. Decode and replay use
the convolution and SSM states supplied by the inference context.
"""
