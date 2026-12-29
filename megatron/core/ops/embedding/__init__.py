# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Embedding lookups over a local vocabulary shard.

Token IDs of shape [*S] and a shard of shape [V_local, H] produce [*S, H] embeddings
with zeros for IDs outside the shard. The caller owns the weights and any cross-rank reduction.
"""
