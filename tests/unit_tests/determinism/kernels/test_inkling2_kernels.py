# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact replay of the Inkling 2 operators that run through ``torch.compile`` or dispatch attention.

With ``inkling2_compile_ops``, the Inkling 2 decoder runs its FP32 operators
(``modeling_inkling2/ops.py``) as compiled graphs. Its relative-sink attention always runs
through compiled FlexAttention (``modeling_inkling2/attention.py``), whose backward also produces
the gradients of the relative logits and of the sink. The image encoder's attention
(``modeling_inkling2/vision.py``) calls ``F.scaled_dot_product_attention`` once per image. Shapes
follow Inkling-2-Small: hidden size 4608, 48 query and 8 KV heads of width 128, relative logits over
1024 distances, short convolutions of width 4, and a 1024-wide image encoder with 16 heads. The
experts' SiTU-GLU is Megatron Core's (``fused_bias_swiglu``).
"""

import contextlib
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers", minversion="5.23")

from megatron.bridge.models.inkling.modeling_inkling2 import ops
from megatron.bridge.models.inkling.modeling_inkling2.attention import (
    context_parallel_relative_sink_attention,
    relative_sink_attention,
)
from megatron.bridge.models.inkling.modeling_inkling2.context_parallel import (
    context_parallel_layout,
)
from megatron.bridge.models.inkling.modeling_inkling2.loop import Inkling2LoopController
from megatron.bridge.models.inkling.modeling_inkling2.vision import Inkling2VisionAttention
from tests.unit_tests.determinism.kernels.harness import (
    CONTENTION_TOKENS,
    assert_module_replays_bit_exact,
    assert_replays_bit_exact,
    seeded,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

HIDDEN, HEADS, KV_HEADS, HEAD_DIM, EXTENT, WIDTH = 4608, 48, 8, 128, 1024, 4
QK_CLIP, REL_CLIP = 22.627416997969522, 8.0
# Packed documents: two are longer than the relative-logit extent and the sliding window, and
# every length divides by twice the context-parallel size.
PACKED = (0, 512, 2048, CONTENTION_TOKENS)


def _randn(*shape: int, scale: float = 1.0, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    return (torch.randn(*shape, device="cuda") * scale).to(dtype).requires_grad_()


def _tokens(packed: bool) -> tuple[int, torch.Tensor | None]:
    """Return the batch size and document boundaries of a ``CONTENTION_TOKENS``-long batch."""
    if packed:
        return 1, torch.tensor(PACKED, dtype=torch.int32, device="cuda")
    return 2, None


@pytest.mark.parametrize("normalize_values", [False, True], ids=("raw_values", "normalized"))
@pytest.mark.parametrize("partial_addend", [False, True], ids=("partial", "partial_addend"))
def test_attn_res_mix_replay(normalize_values, partial_addend):
    seeded()
    num_sources, num_queries = 4, 3
    sources = [_randn(CONTENTION_TOKENS, 1, HIDDEN) for _ in range(num_sources)]
    queries = _randn(num_queries, HIDDEN, scale=0.02, dtype=torch.float32)
    addend = _randn(CONTENTION_TOKENS, 1, HIDDEN) if partial_addend else None

    def mix(*tensors):
        *sources, queries, addend = tensors
        return ops.attn_res_mix(
            sources,
            queries,
            normalize_values=normalize_values,
            partial_addend=addend,
            compiled=True,
        )

    _, grads = assert_replays_bit_exact(
        mix,
        (*sources, queries, addend),
        grad_outputs={"out": torch.randn(num_queries, CONTENTION_TOKENS, 1, HIDDEN, device="cuda")},
        contention=True,
        what=f"AttnRes mixture normalize_values={normalize_values} addend={partial_addend}",
    )
    assert len(grads) == num_sources + 1 + int(partial_addend)


def test_residual_add_replay():
    seeded()
    partial, attention, mlp = (_randn(CONTENTION_TOKENS, 1, HIDDEN) for _ in range(3))

    def add(partial, attention, mlp):
        return ops.residual_add(partial, attention, mlp, compiled=True)

    _, grads = assert_replays_bit_exact(
        add,
        (partial, attention, mlp),
        grad_outputs={"out": torch.randn_like(partial)},
        contention=True,
        what="FP32 residual add",
    )
    assert len(grads) == 3


@pytest.mark.parametrize("packed", [False, True], ids=("batched", "packed"))
def test_static_short_conv_replay(packed):
    seeded()
    batch, cu_seqlens = _tokens(packed)
    x = _randn(CONTENTION_TOKENS, batch, HIDDEN)
    weight = _randn(HIDDEN, WIDTH, scale=0.5)
    positions = ops.document_positions(CONTENTION_TOKENS, batch, x.device, cu_seqlens)

    def conv(x, weight):
        return ops.static_short_conv(x, weight, positions, compiled=True)

    _, grads = assert_replays_bit_exact(
        conv,
        (x, weight),
        grad_outputs={"out": torch.randn_like(x)},
        contention=True,
        what=f"static short convolution packed={packed}",
    )
    assert len(grads) == 2


@pytest.mark.parametrize("packed", [False, True], ids=("batched", "packed"))
def test_dynamic_short_conv_replay(packed):
    seeded()
    batch, cu_seqlens = _tokens(packed)
    channels = KV_HEADS * HEAD_DIM
    x = _randn(CONTENTION_TOKENS, batch, channels)
    static = _randn(WIDTH, channels, scale=0.5)
    dynamic = _randn(CONTENTION_TOKENS, batch, KV_HEADS, WIDTH, scale=0.5)
    positions = ops.document_positions(CONTENTION_TOKENS, batch, x.device, cu_seqlens)

    def conv(x, static, dynamic):
        return ops.dynamic_short_conv(x, static, dynamic, positions, compiled=True)

    _, grads = assert_replays_bit_exact(
        conv,
        (x, static, dynamic),
        grad_outputs={"out": torch.randn_like(x)},
        contention=True,
        what=f"dynamic short convolution packed={packed}",
    )
    assert len(grads) == 3


@pytest.mark.parametrize("scaled", [False, True], ids=("plain", "scaled"))
def test_l2_clip_replay(scaled):
    seeded()
    # Per-token magnitudes put some vectors above the threshold and leave others unclipped.
    magnitude = torch.rand(CONTENTION_TOKENS, 1, 1, 1, device="cuda") * 4
    x = (torch.randn(CONTENTION_TOKENS, 1, HEADS, HEAD_DIM, device="cuda") * magnitude).bfloat16()
    x.requires_grad_()
    scale = (1 + _randn(HEADS, HEAD_DIM, scale=0.1).detach()).requires_grad_() if scaled else None
    # The full-attention length scaling, an FP32 factor per token.
    tau = (1 + torch.rand(CONTENTION_TOKENS, 1, device="cuda")).requires_grad_() if scaled else None

    def clip(x, scale, tau):
        return ops.l2_clip(x, QK_CLIP, scale=scale, output_scale=tau, compiled=True)

    _, grads = assert_replays_bit_exact(
        clip,
        (x, scale, tau),
        grad_outputs={"out": torch.randn_like(x)},
        contention=True,
        what=f"L2 clip scaled={scaled}",
    )
    assert len(grads) == (3 if scaled else 1)


def _attention_inputs(query_tokens: int, key_tokens: int, batch: int) -> tuple[torch.Tensor, ...]:
    query = _randn(query_tokens, batch, HEADS, HEAD_DIM, scale=2.0)
    key = _randn(key_tokens, batch, KV_HEADS, HEAD_DIM, scale=2.0)
    value = _randn(key_tokens, batch, KV_HEADS, HEAD_DIM)
    # Relative logits of L2-clipped R projections (norm <= 8) through the 16-wide projection.
    rel_logits = _randn(batch, HEADS, query_tokens, EXTENT, scale=REL_CLIP / 4)
    sink = _randn(batch, HEADS, query_tokens, scale=2.0, dtype=torch.float32)
    return query, key, value, rel_logits, sink


@pytest.mark.parametrize("window", [None, EXTENT], ids=("global", "sliding_window"))
@pytest.mark.parametrize("packed", [False, True], ids=("batched", "packed"))
def test_relative_sink_attention_replay(window, packed):
    seeded()
    batch, cu_seqlens = _tokens(packed)
    inputs = _attention_inputs(CONTENTION_TOKENS, CONTENTION_TOKENS, batch)

    def attention(query, key, value, rel_logits, sink):
        return relative_sink_attention(
            query,
            key,
            value,
            rel_logits,
            sink,
            window=window,
            cu_seqlens=cu_seqlens,
            out_dtype=torch.float32,
        )

    _, grads = assert_replays_bit_exact(
        attention,
        inputs,
        grad_outputs={"out": torch.randn(CONTENTION_TOKENS, batch, HEADS, HEAD_DIM, device="cuda")},
        contention=True,
        what=f"FlexAttention relative-sink attention window={window} packed={packed}",
    )
    assert len(grads) == 5


class _Group:
    """Stand-in for a context-parallel process group; layouts read only its size and rank."""

    def __init__(self, size: int, rank: int) -> None:
        self._size, self._rank = size, rank

    def size(self) -> int:
        return self._size

    def rank(self) -> int:
        return self._rank


@pytest.mark.parametrize("window", [None, EXTENT], ids=("global", "sliding_window"))
@pytest.mark.parametrize("cp_rank", [0, 1])
def test_context_parallel_relative_sink_attention_replay(window, cp_rank):
    """One context-parallel rank's queries over the gathered keys and values of the sequence."""
    seeded()
    cp_size = 2
    cu_seqlens = torch.tensor(PACKED, dtype=torch.int32, device="cuda")
    layout = context_parallel_layout(
        _Group(cp_size, cp_rank),
        local_tokens=CONTENTION_TOKENS // cp_size,
        batch=1,
        device=torch.device("cuda"),
        width=WIDTH,
        cu_seqlens=cu_seqlens,
    )
    inputs = _attention_inputs(CONTENTION_TOKENS // cp_size, CONTENTION_TOKENS, 1)

    def attention(query, key, value, rel_logits, sink):
        return context_parallel_relative_sink_attention(
            query,
            key,
            value,
            rel_logits,
            sink,
            window=window,
            layout=layout,
            out_dtype=torch.float32,
        )

    _, grads = assert_replays_bit_exact(
        attention,
        inputs,
        grad_outputs={
            "out": torch.randn(CONTENTION_TOKENS // cp_size, 1, HEADS, HEAD_DIM, device="cuda")
        },
        contention=True,
        what=f"context-parallel FlexAttention window={window} rank={cp_rank}",
    )
    assert len(grads) == 5


@contextlib.contextmanager
def _deterministic_mode():
    """``torch.use_deterministic_algorithms(True)`` as ``--deterministic-mode`` sets it (errors, not warnings)."""
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


def _image_positions(grids: list[tuple[int, int]]) -> torch.Tensor:
    """(row, column) of each token, as the encoder sets them: the CLS token at (0, 0), patches from 1."""
    positions = []
    for height, width in grids:
        index = torch.arange(height * width)
        patches = torch.stack((index // width, index % width), dim=-1) + 1
        positions.append(torch.cat((torch.zeros(1, 2, dtype=torch.long), patches)))
    return torch.cat(positions).cuda()


def test_vision_attention_replay():
    """Attention within each of several images, with the input and parameter gradients."""
    seeded()
    width, heads = 1024, 16
    # Native-patch grids of three images; each image adds its CLS token.
    grids = [(16, 16), (24, 32), (8, 8)]
    lengths = [1 + height * width for height, width in grids]
    attention = Inkling2VisionAttention(width, heads).cuda().bfloat16()
    hidden = torch.randn(sum(lengths), width, device="cuda").bfloat16().requires_grad_()
    positions = _image_positions(grids)

    with _deterministic_mode():
        _, grads = assert_module_replays_bit_exact(
            attention,
            (hidden, positions, lengths),
            grad_output=torch.randn(sum(lengths), width, device="cuda").bfloat16(),
            contention=True,
            what="image encoder attention",
        )
    # Four projections with weights and biases, and the input.
    assert len(grads) == 9


def test_loop_controller_replay():
    """Compiled cross-pass controller norm and gated mixture at Inkling-2-Mini width."""
    seeded()
    hidden, rank = 2304, 64
    config = SimpleNamespace(
        hidden_size=hidden,
        inkling2_loop_gate_rank=rank,
        params_dtype=torch.bfloat16,
        layernorm_epsilon=1e-6,
        perform_initialization=True,
        init_method=lambda p: torch.nn.init.normal_(p, mean=0.0, std=0.02),
        inkling2_compile_ops=True,
    )
    controller = Inkling2LoopController(config)
    dest = _randn(CONTENTION_TOKENS, 1, hidden, dtype=torch.float32)
    message = _randn(CONTENTION_TOKENS, 1, hidden, dtype=torch.float32)

    _, grads = assert_module_replays_bit_exact(
        controller,
        (dest, message),
        grad_output=torch.randn(CONTENTION_TOKENS, 1, hidden, device="cuda"),
        contention=True,
        what="Inkling2LoopController compiled norm and mix",
    )
    # Two inputs (dest, message) and three parameters (down, gain, forget).
    assert len(grads) == 5
