# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""The shared-prefix fields of PackedSeqParams: the plan, its checks and the refusals.

These tests run on the CPU.
"""

import copy
import dataclasses
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.models.hybrid.hybrid_block import HybridStack
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.models.hybrid.layers.utils import invoke_custom_layer
from megatron.core.packed_seq_params import PackedSeqParams, require_flat
from megatron.core.shared_prefix import (
    capturing_cuda_graph,
    check_shared_prefix_rows,
    get_shared_prefix_plan,
)
from megatron.core.transformer import cuda_graphs
from megatron.core.transformer.attention import Attention
from megatron.core.transformer.enums import AttnMaskType, CudaGraphModule
from megatron.core.transformer.multi_token_prediction import (
    MultiTokenPredictionBlock,
    check_shared_prefix_mtp,
    process_mtp_loss,
)
from megatron.core.transformer.transformer_block import TransformerBlock
from megatron.core.transformer.transformer_layer import MoETransformerLayer
from megatron.core.transformer.transformer_layer_mixins import (
    TECudaGraphHyperConnectionTransformerLayerMixin,
    TECudaGraphTransformerLayerMixin,
)

# Six segments with a halo of 2. Segments 0 and 1 hold a prompt, segment 3 is empty, segments
# 2 and 5 continue 6 tokens of segment 0, and segment 4 continues 4 tokens of segment 1.
PACK = dict(
    real=[10, 7, 5, 0, 3, 4],
    slots=[12, 8, 8, 0, 4, 4],
    prefix=[-1, -1, 0, -1, 1, 0],
    prefix_len=[0, 0, 6, 0, 4, 6],
    halo=2,
    total_tokens=36,
    qkv_format="thd",
)


def _pack(**changes) -> PackedSeqParams:
    """PACK with ``changes``: a new value, or {index: value} for one entry of a list."""
    fields = copy.deepcopy(PACK)
    for name, change in changes.items():
        if isinstance(change, dict):
            for index, value in change.items():
                fields[name][index] = value
        else:
            fields[name] = change

    def cumulative(lengths):
        return torch.tensor([sum(lengths[:end]) for end in range(len(lengths) + 1)]).int()

    def optional(values):
        return None if values is None else torch.tensor(values, dtype=torch.int32)

    real, padded = cumulative(fields["real"]), cumulative(fields["slots"])
    return PackedSeqParams(
        qkv_format=fields["qkv_format"],
        cu_seqlens_q=real,
        cu_seqlens_kv=real,
        cu_seqlens_q_padded=padded,
        cu_seqlens_kv_padded=padded,
        max_seqlen_q=12,
        max_seqlen_kv=12,
        total_tokens=fields["total_tokens"],
        seq_prefix=optional(fields["prefix"]),
        seq_prefix_len=optional(fields["prefix_len"]),
        seq_prefix_halo=fields["halo"],
    )


def _flat_pack() -> PackedSeqParams:
    return _pack(prefix=None, prefix_len=None, halo=None)


def _rows(*ranges):
    return [row for start, stop in ranges for row in range(start, stop)]


def test_plan_geometry():
    """Every segment reads the head of its prefix and then its own rows, at padded offsets."""
    pack = _pack()
    plan = get_shared_prefix_plan(pack)

    assert plan.q_index.tolist() == _rows((0, 10), (12, 19), (20, 25), (28, 31), (32, 36))
    assert plan.kv_index.tolist() == _rows(
        (0, 10), (12, 19), (0, 6), (20, 25), (12, 16), (28, 31), (0, 6), (32, 36)
    )
    # The empty segment has no entry.
    assert plan.cu_seqlens_q.tolist() == [0, 10, 17, 22, 25, 29]
    assert plan.cu_seqlens_kv.tolist() == [0, 10, 17, 28, 35, 45]
    assert (plan.max_seqlen_q, plan.max_seqlen_kv) == (10, 11)
    assert plan.start_positions.tolist() == [0, 0, 6, 0, 4, 6]
    # Rows of the padded layout, and positions a dependent's slot reaches (6 + 8).
    assert (plan.num_real_tokens, plan.num_rows, plan.num_positions) == (29, 36, 14)
    assert get_shared_prefix_plan(pack) is plan
    # A copy with other fields derives its own plan.
    shorter_head = dataclasses.replace(pack, seq_prefix_len=torch.tensor([0, 0, 5, 0, 4, 6]))
    assert get_shared_prefix_plan(shorter_head).cu_seqlens_kv.tolist() == [0, 10, 17, 27, 34, 44]


def _geometry(plan) -> list:
    """The rows, boundaries, positions and sizes of a plan, as plain values."""
    fields = (
        plan.q_index,
        plan.kv_index,
        plan.cu_seqlens_q,
        plan.cu_seqlens_kv,
        plan.start_positions,
        plan.max_seqlen_q,
        plan.max_seqlen_kv,
        plan.num_rows,
        plan.num_positions,
    )
    return [value.tolist() if torch.is_tensor(value) else value for value in fields]


def test_plan_follows_seq_prefix_written_in_place():
    """A dependent segment that an in-place write moves from segment 0 to segment 1, after the
    plan was derived, reads the rows of segment 1."""
    pack = _pack(prefix_len={2: 4})
    earlier = get_shared_prefix_plan(pack)
    # The keys of segment 2 follow the 10 rows of segment 0 and the 7 rows of segment 1.
    assert earlier.kv_index.tolist()[17:21] == _rows((0, 4))
    pack.seq_prefix[2] = 1
    plan = get_shared_prefix_plan(pack)
    assert plan.kv_index.tolist()[17:21] == _rows((12, 16))
    # Derived once for the changed pack.
    assert get_shared_prefix_plan(pack) is plan
    # The earlier plan is not written to: the graph of an earlier forward can hold its rows.
    assert earlier.kv_index.tolist()[17:21] == _rows((0, 4))


def _shorter_head(pack):
    # Through a view: segment 2 continues 5 tokens instead of 6.
    pack.seq_prefix_len[2:3].fill_(5)


def _fewer_tokens(pack):
    # Segment 2 stores 4 tokens instead of 5.
    pack.cu_seqlens_q[3:] -= 1


def _moved_slot(pack):
    # The slot of segment 2 starts one row earlier, on the pad row of segment 1.
    pack.cu_seqlens_q_padded[2] -= 1


def _another_tensor(pack):
    # The field is set to another tensor: segment 4 continues segment 0 instead of segment 1.
    pack.seq_prefix = torch.tensor([-1, -1, 0, -1, 0, 0], dtype=torch.int32)


@pytest.mark.parametrize(
    "change, changes",
    [
        (_shorter_head, dict(prefix_len={2: 5})),
        (_fewer_tokens, dict(real={2: 4})),
        (_moved_slot, dict(slots={1: 7, 2: 9})),
        (_another_tensor, dict(prefix={4: 0})),
    ],
    ids=["seq_prefix_len", "cu_seqlens_q", "cu_seqlens_q_padded", "seq_prefix_set_again"],
)
def test_plan_follows_a_changed_pack(change, changes):
    """A pack that changes after its plan was derived gets the plan of a new pack with its
    fields: after an in-place write to each layout tensor and after a field is set again."""
    pack = _pack()
    earlier = get_shared_prefix_plan(pack)
    change(pack)
    plan = get_shared_prefix_plan(pack)
    assert _geometry(plan) == _geometry(get_shared_prefix_plan(_pack(**changes)))
    assert _geometry(plan) != _geometry(earlier)
    assert get_shared_prefix_plan(pack) is plan


@pytest.mark.parametrize(
    "field, value, message",
    [
        (
            "seq_prefix",
            torch.tensor([-1, -1, 0, -1, 1, 2], dtype=torch.int32),
            "segment 5 must continue an independent segment, not 2",
        ),
        ("seq_prefix_halo", 5, "leave 5 halo tokens after it"),
        ("total_tokens", 18, "tokens of all context-parallel ranks"),
    ],
    ids=["seq_prefix", "seq_prefix_halo", "total_tokens"],
)
def test_plan_checks_a_changed_pack(field, value, message):
    """A change that makes the pack inconsistent is refused, as a new pack with it is."""
    pack = _pack()
    get_shared_prefix_plan(pack)
    setattr(pack, field, value)
    with pytest.raises(ValueError, match=message):
        get_shared_prefix_plan(pack)


def test_plan_is_derived_for_the_device_asked():
    """One pack that is read for two devices gets a plan on each."""
    pack = _pack()
    assert get_shared_prefix_plan(pack).q_index.device.type == "cpu"
    assert get_shared_prefix_plan(pack, device="meta").q_index.device.type == "meta"
    assert get_shared_prefix_plan(pack).q_index.device.type == "cpu"


@pytest.mark.parametrize(
    "duplicate",
    [copy.copy, copy.deepcopy, lambda pack: pickle.loads(pickle.dumps(pack))],
    ids=["copy", "deepcopy", "pickle"],
)
def test_copy_of_a_pack_derives_its_own_plan(duplicate):
    """A copy does not carry the cached plan of its source, which is out of date here."""
    pack = _pack(prefix_len={2: 4})
    get_shared_prefix_plan(pack)
    pack.seq_prefix[2] = 1
    copied = duplicate(pack)
    carried = copied.seq_prefix_cache
    plan = get_shared_prefix_plan(copied)
    assert plan.kv_index.tolist()[17:21] == _rows((12, 16))
    assert carried is None
    assert get_shared_prefix_plan(copied) is plan


def test_plan_of_inference_tensors_follows_a_changed_pack():
    """A tensor created in inference mode has no version counter: the plan is derived per call."""
    with torch.inference_mode():
        pack = _pack(prefix_len={2: 4})
        get_shared_prefix_plan(pack)
        pack.seq_prefix[2] = 1
        plan = get_shared_prefix_plan(pack)
    assert plan.kv_index.tolist()[17:21] == _rows((12, 16))


def test_plan_of_a_field_that_is_not_a_tensor_follows_a_changed_pack():
    """A field without a version counter, a NumPy array here: the plan is derived per call."""
    pack = _pack(prefix_len={2: 4})
    pack.seq_prefix = pack.seq_prefix.numpy()
    assert get_shared_prefix_plan(pack).kv_index.tolist()[17:21] == _rows((0, 4))
    pack.seq_prefix[2] = 1
    assert get_shared_prefix_plan(pack).kv_index.tolist()[17:21] == _rows((12, 16))


def test_plan_derived_in_inference_mode_is_not_reused_outside_it():
    """A plan derived in inference mode holds inference tensors. A backward cannot save them."""
    pack = _pack()
    with torch.inference_mode():
        inside = get_shared_prefix_plan(pack)
        assert get_shared_prefix_plan(pack) is inside
    plan = get_shared_prefix_plan(pack)
    keys = torch.ones(36, requires_grad=True)
    keys.index_select(0, plan.kv_index).sum().backward()
    # Segment 0 and its two dependents read rows 0 to 5.
    assert keys.grad[:6].tolist() == [3.0] * 6
    assert get_shared_prefix_plan(pack) is plan


@pytest.mark.parametrize(
    "changes, message",
    [
        (dict(halo=None), "seq_prefix_halo >= 1"),
        (dict(halo=0), "seq_prefix_halo >= 1"),
        (dict(prefix_len=None), "seq_prefix_len"),
        (dict(qkv_format="sbhd"), "qkv_format 'thd'"),
        (dict(prefix=[-1, -1, 0, -1, 1]), "one entry per cu_seqlens_q segment"),
        # The token count of one of two context-parallel ranks.
        (dict(total_tokens=18), "tokens of all context-parallel ranks"),
        (dict(slots={1: 6}), "segment 1 has 7 tokens in a slot of 6"),
        (dict(prefix_len={1: 3}), "independent segment 1 has seq_prefix_len 3"),
        (dict(prefix={5: 2}), "segment 5 must continue an independent segment, not 2"),
        (dict(prefix={2: 2}), "segment 2 must continue an independent segment, not 2"),
        (dict(prefix={2: 6}), "segment 2 must continue an independent segment, not 6"),
        (dict(prefix={2: -2}), "segment 2 must continue an independent segment, not -2"),
        (dict(prefix_len={2: 9}), "leave 2 halo tokens after it"),
        (dict(prefix_len={2: 0}), "the head must be non-empty"),
        (dict(real={4: 1}), "segment 4 has 1 tokens, fewer than the halo of 2"),
    ],
)
def test_plan_refuses_an_inconsistent_pack(changes, message):
    with pytest.raises(ValueError, match=message):
        get_shared_prefix_plan(_pack(**changes))


def test_require_flat():
    require_flat(None, "consumer")
    require_flat(_flat_pack(), "consumer")
    with pytest.raises(NotImplementedError, match="consumer does not yet"):
        require_flat(_pack(), "consumer")


@pytest.mark.parametrize("state", ["capturing", "warmup", "captured_stream"])
def test_capturing_cuda_graph(monkeypatch, state):
    """A capture of the whole iteration sets no flag of cuda_graphs; the stream tells."""
    assert not capturing_cuda_graph()
    if state == "captured_stream":
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    else:
        monkeypatch.setattr(cuda_graphs, f"_IS_GRAPH_{state.upper()}", True)
    assert capturing_cuda_graph()


def _model_config(**changes) -> SimpleNamespace:
    """The settings the model check and the entry of the two models read."""
    defaults = dict(
        mtp_num_layers=1,
        attention_cp_layout="zigzag",
        linear_cp_layout="zigzag",
        context_parallel_size=1,
        fine_grained_activation_offloading=False,
        moe_paged_stash=False,
    )
    return SimpleNamespace(**{**defaults, **changes})


@pytest.mark.parametrize(
    "config, halo, error, message",
    [
        (dict(mtp_num_layers=2), 2, ValueError, "MTP with 2 depths needs seq_prefix_halo >= 3"),
        (dict(mtp_num_layers=None), None, ValueError, "needs seq_prefix_halo >= 1, got None"),
        (dict(attention_cp_layout="contiguous"), 2, NotImplementedError, "zigzag CP layout"),
        (
            dict(linear_cp_layout="contiguous", context_parallel_size=2),
            2,
            NotImplementedError,
            "zigzag CP layout",
        ),
        (dict(mtp_hsm=True), 2, NotImplementedError, "hidden-state mixing"),
        (dict(hidden_dropout=0.1), 2, NotImplementedError, "hidden dropout"),
        (dict(batch_invariant_mode=True), 2, NotImplementedError, "batch-invariant mode"),
        (dict(graph_warmup=True), 2, NotImplementedError, "CUDA graphs"),
    ],
)
def test_model_check_refuses(monkeypatch, config, halo, error, message):
    """The check GPTModel and HybridModel run on every forward."""
    # Accepted: a halo of at least MTP depth + 1, and the contiguous layout of the rows without
    # context parallelism.
    check_shared_prefix_mtp(_pack(halo=3), _model_config(linear_cp_layout="contiguous"))
    monkeypatch.setattr(cuda_graphs, "_IS_GRAPH_WARMUP", config.get("graph_warmup", False))
    config = _model_config(**config)
    with pytest.raises(error, match=message):
        check_shared_prefix_mtp(_pack(halo=halo), config)
    # A flat pack is never refused.
    check_shared_prefix_mtp(_flat_pack(), config)


@pytest.mark.parametrize(
    "entry, config, arguments, message",
    [
        (GPTModel.forward, {}, dict(inference_context=object()), "inference does not yet"),
        (HybridModel.forward, {}, dict(inference_context=object()), "inference does not yet"),
        (GPTModel.build_schedule_plan, dict(hidden_dropout=0.1), {}, "hidden dropout"),
        (
            HybridModel.forward,
            {},
            dict(decoder_input=torch.zeros(36, 1, 4)),
            "MTP on precomputed embeddings",
        ),
    ],
)
def test_model_entry_refuses(entry, config, arguments, message):
    """Both models refuse an inference context, whose branches never read the pack, and the
    entry of the schedule plan runs the model check too. HybridModel refuses the embeddings a
    caller computed when its MTP would roll them."""
    model = SimpleNamespace(config=_model_config(**config), mtp_process=True)
    with pytest.raises(NotImplementedError, match=message):
        entry(model, None, None, None, packed_seq_params=_pack(), **arguments)


def _core_attention(attention_dropout) -> SimpleNamespace:
    """A core attention module that holds a dropout of its own: Transformer Engine stores a
    number, DotProductAttention a torch.nn.Dropout."""
    return SimpleNamespace(supports_shared_prefix=True, attention_dropout=attention_dropout)


def _attention(**changes) -> SimpleNamespace:
    """What _check_shared_prefix_call reads of an attention layer that passes it."""
    config = dict(
        attention_dropout=0.0,
        window_size=None,
        fp8_dot_product_attention=False,
        fp8_multi_head_attention=False,
        qk_clip=False,
        log_max_attention_logit=False,
        attn_logit_softcapping=None,
        attention_cp_layout="zigzag",
        softmax_type="vanilla",
    )
    layer = dict(core_attention=SimpleNamespace(supports_shared_prefix=True), attention_type="self")
    for name, value in changes.items():
        (layer if name in layer else config)[name] = value
    return SimpleNamespace(config=SimpleNamespace(**config), **layer)


@pytest.mark.parametrize(
    "layer, call, error, message",
    [
        (dict(core_attention=SimpleNamespace()), {}, NotImplementedError, "core attention"),
        (dict(attention_type="cross"), {}, NotImplementedError, "cross attention"),
        (dict(attention_dropout=0.1), {}, NotImplementedError, "attention dropout"),
        (dict(window_size=(8, 0)), {}, NotImplementedError, "sliding-window attention"),
        (dict(fp8_dot_product_attention=True), {}, NotImplementedError, "FP8 attention"),
        (dict(log_max_attention_logit=True), {}, NotImplementedError, "qk-clip statistics"),
        (dict(attn_logit_softcapping=30.0), {}, NotImplementedError, "logit softcapping"),
        (dict(mrope_section=[2, 2]), {}, NotImplementedError, "multimodal RoPE"),
        (dict(attention_cp_layout="contiguous"), {}, NotImplementedError, "contiguous"),
        (
            {},
            dict(cp_size=2, heads=3),
            NotImplementedError,
            "size 2 with 3 heads over 2 key-value heads",
        ),
        (
            dict(softmax_type="learnable"),
            dict(cp_size=2),
            NotImplementedError,
            "learnable softmax under context parallelism",
        ),
        ({}, dict(graph_warmup=True), NotImplementedError, "CUDA graphs"),
        ({}, dict(inference_context=object()), NotImplementedError, "inference"),
        ({}, dict(extra_kwargs=dict(x=None)), NotImplementedError, "extra inputs"),
        ({}, dict(attention_mask=torch.ones(1)), ValueError, "no attention mask or bias"),
        ({}, dict(attn_mask_type=AttnMaskType.no_mask), ValueError, "attention is causal"),
        # The spec of the core attention module passed a dropout; the config says zero. The
        # module holds it as a number, as a NumPy scalar or as a torch.nn.Dropout.
        (
            dict(core_attention=_core_attention(0.1)),
            {},
            NotImplementedError,
            "attention dropout of the core attention module",
        ),
        (
            dict(core_attention=_core_attention(np.float32(0.1))),
            {},
            NotImplementedError,
            "attention dropout of the core attention module",
        ),
        (
            dict(core_attention=_core_attention(torch.nn.Dropout(0.1))),
            {},
            NotImplementedError,
            "attention dropout of the core attention module",
        ),
        # The config has a dropout and the spec passed zero: still refused.
        (
            dict(attention_dropout=0.1, core_attention=_core_attention(0.0)),
            {},
            NotImplementedError,
            "attention dropout",
        ),
        # 8 heads over 1 key-value group at tensor-parallel size 4: a rank holds 2 query heads.
        (
            {},
            dict(cp_size=4, heads=2, kv_heads=1),
            NotImplementedError,
            "size 4 with 2 heads over 1 key-value heads",
        ),
    ],
)
def test_attention_check_refuses(monkeypatch, layer, call, error, message):
    """Every setting and input the gathered attention call does not reproduce exactly."""

    def check(layer, call):
        cp_size = call.get("cp_size", 1)
        monkeypatch.setattr(cuda_graphs, "_IS_GRAPH_WARMUP", call.get("graph_warmup", False))
        Attention._check_shared_prefix_call(
            _attention(**layer),
            call.get("inference_context"),
            call.get("attention_mask"),
            None,
            call.get("attn_mask_type", AttnMaskType.causal),
            call.get("extra_kwargs", {}),
            SimpleNamespace(size=lambda: cp_size),
            # Query and key of this rank: [tokens, heads, head dim].
            torch.zeros(1, call.get("heads", 8), 4),
            torch.zeros(1, call.get("kv_heads", 2), 4),
        )

    # The stand-in passes, also at context-parallel size 2.
    check({}, dict(cp_size=2))
    # So does a core attention module that holds no number under the name.
    check(dict(core_attention=_core_attention(None)), {})
    with pytest.raises(error, match=message):
        check(layer, call)


def test_core_attention_refuses_unless_checked():
    """An attention class with a forward of its own, which calls the core-attention helpers
    without the checks and the rotary start positions, does not get the gathered call."""
    tokens = torch.zeros(36, 2, 4)
    with pytest.raises(NotImplementedError, match="SimpleNamespace does not yet"):
        Attention._run_core_attention(
            SimpleNamespace(), tokens, tokens, tokens, None, packed_seq_params=_pack()
        )


@pytest.mark.parametrize("rows", [18, 40])
def test_gathered_call_refuses_rows_that_differ_from_the_layout(rows):
    """Without total_tokens the plan cannot tell that the pack counts the rows of all
    context-parallel ranks and attention got the rows of one. A tensor with rows after the last
    slot is refused too. A layer without RoPE gets the check here."""
    layer = SimpleNamespace(pg_collection=SimpleNamespace(cp=None))
    tokens = torch.zeros(rows, 2, 4)
    with pytest.raises(ValueError, match=f"spans 36 rows but attention received {rows} tokens"):
        Attention._shared_prefix_core_attention(
            layer, tokens, tokens, tokens, _pack(total_tokens=None)
        )


def test_row_check_names_its_consumer():
    """A consumer other than attention reports the rows under its own name."""
    plan = get_shared_prefix_plan(_pack(total_tokens=None))
    with pytest.raises(ValueError, match="spans 36 rows but the mixer received 18 tokens"):
        check_shared_prefix_rows(plan, 18, consumer="the mixer")


@pytest.mark.parametrize(
    "entry, arguments",
    [
        (TransformerBlock.forward, (None, None)),
        (HybridStack.forward, (None, None)),
        # The MTP layers of a GPTModel are outside its decoder stack.
        (MultiTokenPredictionBlock.forward, (None, None, None, None)),
        # The schedule plan runs the layers of the model without the forward of their stacks.
        (GPTModel.build_schedule_plan, (None, None, None)),
    ],
    ids=["TransformerBlock", "HybridStack", "MultiTokenPredictionBlock", "schedule_plan"],
)
def test_stack_refuses_hidden_dropout_of_a_layer(entry, arguments):
    """A layer can have a dropout of its own, which the model check does not see."""
    stack = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])
    stack[1].hidden_dropout = 0.1
    # The entry of the schedule plan runs the model check on the config first.
    stack.config = _model_config()
    with pytest.raises(NotImplementedError, match="hidden dropout"):
        entry(stack, *arguments, packed_seq_params=_pack())


def test_moe_partial_cuda_graphs_refuse():
    """The router graph of a partial CUDA graph is called without the pack, so its statistics
    would count every stored row once."""
    layer = SimpleNamespace(use_partial_cudagraphs=True)
    with pytest.raises(NotImplementedError, match="MoE partial CUDA graphs"):
        MoETransformerLayer._forward_mlp(layer, torch.zeros(36, 1, 8), packed_seq_params=_pack())


def test_mtp_loss_needs_a_loss_mask():
    """Over all tokens the MTP loss would count a reused prompt row once per pack."""
    config = SimpleNamespace(mtp_num_layers=1, attention_cp_layout="zigzag", mtp_detach_heads=False)
    with pytest.raises(ValueError, match="needs a loss_mask"):
        process_mtp_loss(
            hidden_states=torch.zeros(72, 1, 4),
            labels=None,
            loss_mask=None,
            output_layer=None,
            output_weight=None,
            is_training=True,
            compute_language_model_loss=None,
            config=config,
            packed_seq_params=_pack(),
            input_ids=torch.zeros(1, 36, dtype=torch.long),
        )


def test_mtp_block_refuses_precomputed_embeddings():
    """An MTP layer fills a zero row of precomputed embeddings with the mean of the rows a rank
    stores, and a head row is stored once. The block refuses before it reads anything else, so
    every rank layout gets this message and not the one of the contiguous roll."""
    embeddings = torch.ones(36, 1, 4)
    with pytest.raises(NotImplementedError, match="MTP on precomputed embeddings"):
        MultiTokenPredictionBlock.forward(
            SimpleNamespace(),
            None,
            None,
            embeddings,
            None,
            decoder_input=embeddings,
            packed_seq_params=_pack(),
        )


def test_te_cuda_graph_replay_refuses_before_eager_attention():
    """With attention outside the graph the layer runs it eagerly and then drops the pack, so
    the graphed router would see no shared-prefix fields: the refusal must come first."""

    class Layer(TECudaGraphTransformerLayerMixin):
        config = SimpleNamespace(
            cuda_graph_modules=[CudaGraphModule.moe_router], sequence_packing_scheduler=None
        )

        def __init__(self):
            self.attention_calls = 0

        def _forward_attention(self, hidden_states, **kwargs):
            self.attention_calls += 1
            return hidden_states, None

    layer, hidden_states = Layer(), torch.zeros(36, 1, 8)
    with pytest.raises(NotImplementedError, match="CUDA graphs"):
        layer._te_cuda_graph_prepare_replay(hidden_states, packed_seq_params=_pack())
    assert layer.attention_calls == 0
    layer._te_cuda_graph_prepare_replay(hidden_states, packed_seq_params=_flat_pack())
    assert layer.attention_calls == 1


def test_te_cuda_graph_split_replay_of_hyper_connections_refuses():
    """The attention graph split of a layer with hyper connections replays without the method
    of the test above and gives the graph only the flat offsets of a scheduler pack. The
    refusal sits where the pack is replaced by them, before the eager read of the streams."""

    class Layer(TECudaGraphHyperConnectionTransformerLayerMixin):
        def __init__(self, **config):
            self.config = SimpleNamespace(**config)

    layer = Layer(
        mhc_recompute_attn_cuda_graph_split=True,
        cuda_graph_impl="transformer_engine",
        sequence_packing_scheduler="dp_balanced",
    )
    with pytest.raises(NotImplementedError, match="shared-prefix contract"):
        layer._te_cuda_graph_prepare_replay(torch.zeros(36, 1, 8), packed_seq_params=_pack())
    # Without a scheduler a flat pack stays in the arguments.
    arguments = {"packed_seq_params": _flat_pack()}
    layer = Layer(sequence_packing_scheduler=None)
    assert layer._decompose_packed_graph_inputs(arguments) is arguments


def test_custom_hybrid_layer_must_opt_in():
    """A custom layer gets a shared-prefix batch only when it declares that it handles one."""

    class Layer(torch.nn.Module):
        def forward(self, hidden_states, **kwargs):
            return hidden_states

    layer, hidden_states = Layer(), torch.zeros(36, 1, 8)
    with pytest.raises(NotImplementedError, match="Layer does not yet"):
        invoke_custom_layer(layer, hidden_states, packed_seq_params=_pack())
    invoke_custom_layer(layer, hidden_states, packed_seq_params=_flat_pack())
    layer.supports_shared_prefix = True
    invoke_custom_layer(layer, hidden_states, packed_seq_params=_pack())


def test_plan_forks():
    """One fork per (first row of the holder, head length); the rows of a shorter dependent
    end in -1."""
    plan = get_shared_prefix_plan(_pack())
    assert [(start, length, rows.tolist()) for start, length, rows in plan.forks] == [
        (0, 6, [[20, 21, 22, 23, 24], [32, 33, 34, 35, -1]]),
        (12, 4, [[28, 29, 30]]),
    ]
