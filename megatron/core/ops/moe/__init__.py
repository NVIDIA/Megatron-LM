# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""MoE operations over dense routing maps and compact expert indices.

Routing operations own no parameters or process groups. Padding masks are batch-first;
token rows are sequence-first. Implementations are imported from their defining modules.
"""
