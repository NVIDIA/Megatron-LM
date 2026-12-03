# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Actual four-rank PP lane, integer-selector parity and both KV gradient paths."""

from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.checkpoint import checkpoint

from megatron.core.transformer.loop.contiguous_core_cache import ContiguousCoreCache


def _run_stage(rank, init_file):
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=45),
    )
    config = SimpleNamespace(
        dynamic_context_parallel=False,
        context_parallel_size=1,
        loop_prelude_sublayers=4,
        num_layers=14,
        loop_coda_sublayers=6,
        dsa_indexer_topk_freq=2,
        dsa_indexer_topk=3,
        kv_lora_rank=2,
        qk_pos_emb_head_dim=1,
        params_dtype=torch.float64,
    )
    for recompute in (False, True):
        cache = ContiguousCoreCache.begin(dist.group.WORLD, config, 2, 3, 1, False)
        for mb in range(2):
            indices = torch.tensor([[[1, 0], [2, 0], [1, -1]]], dtype=torch.int32)
            lengths = torch.tensor([[2, 2, 1]], dtype=torch.int32)
            x = torch.arange(9, dtype=torch.float64).view(3, 1, 1, 3) / 9 + 0.2 * mb
            x.requires_grad_()

            def run(fn, value):
                if recompute:
                    return checkpoint(fn, value, use_reentrant=False)
                return fn(value)

            if rank == 1:
                scope = cache.for_microbatch(mb)

                def source(arg):
                    hidden = arg
                    for layer in cache.geometry.layers:
                        module = SimpleNamespace(layer_number=layer)
                        kv = hidden.sin()
                        scope.publish(module, "dsa_latent", kv)
                        scope.publish(module, "dsa_topk", indices)
                        scope.publish(module, "dsa_topk_length", lengths)
                        hidden = kv.cos() * hidden
                    return hidden

                hidden = run(source, x)
                scope.finish_source()
                dist.send(hidden.detach(), 2)
                cache.before_p2p(False, True)
                dh = torch.empty_like(hidden)
                dist.recv(dh, 2)
                hidden.backward(dh)

                ref = x.detach().requires_grad_()
                v1 = ref.sin()
                h1 = v1.cos() * ref
                v2 = h1.sin()
                h2 = v2.cos() * h1
                expected = h2 + 3 * v1.sin() + 4 * v2.sin()
                expected.square().sum().backward()
                torch.testing.assert_close(x.grad, ref.grad)
            if rank == 2:
                cache.before_p2p(True, False)
                hidden = torch.empty_like(x)
                dist.recv(hidden, 1)
                hidden.requires_grad_()
                scope = cache.for_microbatch(mb)

                def consume(arg):
                    for layer in cache.geometry.layers:
                        module = SimpleNamespace(layer_number=layer)
                        kv = scope.read(module, "dsa_latent")
                        received = scope.read(module, "dsa_topk")
                        torch.testing.assert_close(received[..., :2], indices)
                        assert (received[..., 2] == -1).all()
                        torch.testing.assert_close(
                            scope.read(module, "dsa_topk_length"), lengths
                        )
                        arg = arg + layer * kv.sin()
                    return arg

                run(consume, hidden).square().sum().backward()
                dist.send(hidden.grad, 1)
        cache.finish()
        dist.barrier()
    # Two outstanding microbatches must never resolve each other's identical layer keys.
    cache = ContiguousCoreCache.begin(dist.group.WORLD, config, 2, 3, 1, True)
    if rank == 2:
        for _ in range(2):
            cache.before_p2p(True, False)
    if rank in (1, 2):
        for mb in range(2):
            scope = cache.for_microbatch(mb)
            for layer in cache.geometry.layers:
                module = SimpleNamespace(layer_number=layer)
                latent = torch.full((3, 1, 1, 3), 10 * mb + layer, dtype=torch.float64)
                support = torch.full((1, 3, 3), mb, dtype=torch.int32)
                lengths = torch.full((1, 3), mb + 1, dtype=torch.int32)
                for key, value in (
                    ("dsa_latent", latent),
                    ("dsa_topk", support),
                    ("dsa_topk_length", lengths),
                ):
                    if rank == 1:
                        scope.publish(module, key, value)
                    else:
                        torch.testing.assert_close(scope.read(module, key), value)
            if rank == 1:
                scope.finish_source()
    cache.finish()
    dist.barrier()
    dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo required")
def test_contiguous_cache_pp4_checkpointed_and_eager(tmp_path):
    mp.spawn(_run_stage, args=(str(tmp_path / "rdzv"),), nprocs=4, join=True)
