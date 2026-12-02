# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Gated DeltaNet (GDN), GDN2 and Kimi Delta Attention (KDA) operations.

The recurrences consume Q, K and V in batch, sequence, head, channel order.
GDN uses scalar gates, GDN2 and KDA use channel-wise gates. The mixers own
their projections and checkpoint mappings. With headwise context parallelism,
they exchange sequence shards for head shards using the supplied process group.
"""
