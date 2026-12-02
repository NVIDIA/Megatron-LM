# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Recurrent mixers used by hybrid models.

Mamba2, gated delta and GDP each own their projections, recurrent updates and
checkpoint mappings. The common modules handle packed sequences, convolution
and per-step inference. Hybrid layer assembly and inference cache allocation
live with the model and inference context, respectively.
"""
