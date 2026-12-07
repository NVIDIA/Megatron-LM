# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Cross-rank selectors keep distinct samples and never require a backward transfer."""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.transformer.loop.ring_selector_p2p import (
    SelectorLink,
    current_ring_selector_link,
    selector_edges,
)


def test_coda_group_ownership():
    config = SimpleNamespace(num_layers=156, loop_coda_sublayers=48, dsa_indexer_topk_freq=4)
    offset = 108
    edges = []
    for count in (9, 9, 6, 0):
        edges.append(selector_edges(config, offset, count * 2, "coda"))
        offset += count * 2
    assert edges == [(None, 63), (63, 71), (71, None), (None, None)]
    with pytest.raises(ValueError, match="only one pipeline edge"):
        selector_edges(config, 110, 2, "coda")


@pytest.mark.parametrize(
    ("widths", "expected"),
    [
        ((6, 8, 6, 8), [(None, 31), (31, 39), (39, None), (None, None)]),
        ((7, 7, 7, 7), [(None, 31), (31, 39), (39, 47), (47, None)]),
    ],
)
def test_core_group_ownership(widths, expected):
    config = SimpleNamespace(
        num_layers=156, loop_prelude_sublayers=52, loop_coda_sublayers=48,
        dsa_indexer_topk_freq=4,
    )
    offset = 52
    edges = []
    for blocks in widths:
        edges.append(selector_edges(config, offset, blocks * 2, "core"))
        offset += blocks * 2
    assert edges == expected


def test_async_selector_requests(monkeypatch):
    # Model a rendezvous whose transfer only completes when the receiver consumes it.
    from megatron.core.transformer.loop import ring_selector_p2p as wire

    pending = []
    monkeypatch.setattr(wire.dist, "P2POp", lambda op, tensor, rank, group: (op, tensor))

    def exchange(ops):
        op, tensor = ops[0]
        if op is wire.dist.irecv:
            transfer = {}
            pending.append(transfer)

            def wait():
                tensor.copy_(transfer["packet"])

        else:
            transfer = next(record for record in pending if "packet" not in record)
            transfer["packet"] = tensor

            def wait():
                assert "packet" in transfer

        return [SimpleNamespace(wait=wait)]

    monkeypatch.setattr(wire.dist, "batch_isend_irecv", exchange)
    endpoints = SimpleNamespace(width=4, recv_pair=object(), send_pair=object(), prev=0, next=1)
    links = [SelectorLink(endpoints) for _ in range(3)]
    for i, link in enumerate(links):
        link.prepost(1, 2, "cpu")
        idx = torch.tensor([[[i, -1, -1], [2, 1, i]]])
        with link.bind():
            assert current_ring_selector_link() is link
            link.publish(idx, None, skv=3, fused=False)
        idx.fill_(-1)
    assert current_ring_selector_link() is None
    for i in (2, 0, 1):
        indices, lengths = links[i].consume()
        assert indices.tolist() == [[[i, -1, -1, -1], [2, 1, i, -1]]]
        assert indices.dtype == lengths.dtype == torch.int32
        assert lengths.tolist() == [[1, 3]]
        links[i].finish_send()
        with pytest.raises(RuntimeError, match="not posted exactly once"):
            links[i].consume()
