# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Chunkwise context parallelism for stateful sequence mixers.

Each rank computes a local recurrence on its sequence shard. The chunkwise
driver gathers the local state summaries across the supplied context-parallel
group to compute each shard's boundary state. GDP provides FLA and cuDNN backend implementations.
"""
