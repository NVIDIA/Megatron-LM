# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Shared SSM convolution, packing, sharding and inference helpers.

Packed sequences carry cumulative lengths. During dynamic inference the mixin
reads the request's convolution and recurrent state from the inference context
and passes the decode and prefill partitions to the mixer.
"""
