# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
import gc
from contextlib import contextmanager
from unittest import mock

import pytest
import torch

from megatron.core.models.common.model_chunk_schedule_plan import (
    TransformerLayerSchedulePlan,
    TransformerModelChunkSchedulePlan,
)
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_decoder_block_spec,
    get_gpt_mtp_block_spec,
)
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.pipeline_parallel.utils import get_comm_stream, get_comp_stream, set_streams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.module import float16_to_fp32
from megatron.core.transformer.moe import fused_a2a
from megatron.core.transformer.moe.token_dispatcher import nccl_ep_release_context
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import is_te_min_version
from tests.unit_tests.a2a_overlap.utils import (
    apply_flex_backend_kwargs,
    compare_captures,
    deterministic_mode,
    get_test_config,
    get_valid_dispatcher_configs,
    get_valid_fp8_flags,
)
from tests.unit_tests.test_utilities import Utils


def build_model(config, use_padding_mask=False, use_mtp_input_mask=False, post_process=True):
    seq_len = 32
    max_seq_len = 300
    # ids = random.sample([i for i in range(max_seq_len)], seq_len)
    ids = [i for i in range(seq_len)]

    # build input tensors
    data = {
        "input_ids": torch.tensor(ids, dtype=torch.int64).repeat((1, 1)).cuda(),
        "labels": torch.tensor(ids, dtype=torch.int64).repeat((1, 1)).cuda(),
        "position_ids": torch.tensor([i for i in range(seq_len)], dtype=torch.int64)
        .repeat((1, 1))
        .cuda(),
        "attention_mask": torch.ones((1, 1, seq_len, seq_len), dtype=bool).cuda(),
    }

    # Optionally add padding_mask with same shape as input_ids
    if use_padding_mask:
        padding_mask = torch.zeros((1, seq_len), dtype=torch.bool).cuda()
        padding_mask[0, -8:] = True
        data["padding_mask"] = padding_mask

    # Optionally add mtp_input_mask, with False holes away from both ends. MTP rolls this
    # mask together with input_ids and then uses it to pick which embedding rows keep a
    # gradient, so the holes must not be symmetric under a one-position shift — otherwise a
    # mask that is rolled one time too many still selects the same rows and the test passes
    # for the wrong reason.
    if use_mtp_input_mask:
        mtp_input_mask = torch.ones((1, seq_len), dtype=torch.bool).cuda()
        mtp_input_mask[0, 5] = False
        mtp_input_mask[0, 11:14] = False
        mtp_input_mask[0, 20] = False
        data["mtp_input_mask"] = mtp_input_mask

    # build layer spec
    transformer_layer_spec = get_gpt_decoder_block_spec(config=config, use_transformer_engine=True)
    mtp_block_spec = (
        get_gpt_mtp_block_spec(config, transformer_layer_spec.layer_specs[-1], True)
        if post_process
        else None
    )

    # build model
    gpt_model = GPTModel(
        config=config,
        transformer_layer_spec=transformer_layer_spec,
        mtp_block_spec=mtp_block_spec,
        vocab_size=128,
        pre_process=True,
        post_process=post_process,
        max_sequence_length=max_seq_len,
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
    )
    f_schedule_plan = gpt_model.build_schedule_plan(**data)
    return gpt_model, f_schedule_plan, data


def _make_b_grad(f_output, late_pp_recv_streams, late_pp_recv_events=None, sleep_cycles=20_000_000):
    """Return ``(b_grad, pre_backward)`` for one backward chunk of the 1F1B pattern.

    Without ``late_pp_recv_streams`` the gradient is ready and there is no hook. Otherwise
    the ones-gradient is produced like a late pipeline receive: on a side stream behind a
    sleep, ready only once ``pre_backward`` has made the current stream wait for it. Any
    schedule op that reads the gradient without being ordered after that hook reads
    uninitialized memory. If ``late_pp_recv_events`` is a list, a timing event recorded when
    the gradient becomes ready is appended to it.
    """
    if late_pp_recv_streams is None:
        return torch.ones_like(f_output), None

    recv_stream = torch.cuda.Stream()
    b_grad = torch.empty_like(f_output)
    recv_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(recv_stream):
        torch.cuda._sleep(sleep_cycles)
        b_grad.fill_(1.0)
    b_grad.record_stream(recv_stream)
    recv_done = torch.cuda.Event(enable_timing=late_pp_recv_events is not None)
    recv_done.record(recv_stream)
    if late_pp_recv_events is not None:
        late_pp_recv_events.append(recv_done)

    def pre_backward(vp_stage=None):
        late_pp_recv_streams.append(torch.cuda.current_stream())
        torch.cuda.current_stream().wait_event(recv_done)

    return b_grad, pre_backward


def run_two_chunk_parity(
    layers,
    extra_kwargs,
    microbatches=1,
    use_padding_mask=False,
    use_mtp_input_mask=False,
    on_plans_built=None,
    on_forward_done=None,
    late_pp_recv_streams=None,
    late_pp_recv_events=None,
    late_pp_recv_sleep_cycles=20_000_000,
    post_process=True,
    chunk_kwargs=None,
    reordered_sum_prefix=None,
):
    """Assert the a2a overlap schedule and the reference forward give the same grads.

    Builds one model per entry in ``layers``, captures reference grads from
    GPTModel.forward/backward, then replays the same inputs through the 1F1B pattern
    (chunk0 fwd -> chunk1 fwd + chunk0 bwd -> chunk1 bwd). ``on_plans_built`` is an
    optional hook for asserting schedule-plan invariants before the overlap run;
    ``on_forward_done`` runs on chunk 0's plan right after its forward-only pass, once per
    microbatch. With ``microbatches > 1`` both paths accumulate grads over that many
    identical microbatches and the plans are rebuilt each round, as in a real 1F1B step.

    With ``late_pp_recv_streams`` (a list), each backward gradient is delivered the way a
    pipeline receive delivers it: written on a side stream after a delay, with a
    ``pre_backward`` hook that makes the current stream wait for it. The stream each hook
    ran on is appended to the list, and with ``late_pp_recv_events`` (a list) a timing event
    recorded when each gradient becomes ready. ``post_process=False`` builds stages without
    the output layer, like every pipeline stage but the last. ``chunk_kwargs`` (a list with
    one dict per chunk) adds config kwargs to one chunk only, e.g. its ``moe_layer_freq``.

    Gradients of parameters under ``reordered_sum_prefix`` are checked by relative error
    instead of bitwise: a layer shared across MTP depths gets one backward call per depth,
    so its bf16 gradient sums round in another order than the reference's single backward.
    """
    assert len(layers) == 2, "the 1F1B pattern below is written for exactly two chunks"

    gpt_models = []
    schedule_plans = []
    ref_captures = []
    datas = []

    with deterministic_mode():
        for chunk_idx, layer_num in enumerate(layers):
            output_tensors = []
            # build config
            config = get_test_config(
                num_layers=layer_num,
                extra_kwargs=_chunk_extra_kwargs(extra_kwargs, chunk_kwargs, chunk_idx),
            )
            # build model
            gpt_model, schedule_plan, data = build_model(
                config,
                use_padding_mask=use_padding_mask,
                use_mtp_input_mask=use_mtp_input_mask,
                post_process=post_process,
            )
            gpt_model.cuda()
            gpt_models.append(gpt_model)
            datas.append(data)
            schedule_plans.append(schedule_plan)

            # run reference
            for _ in range(microbatches):
                loss = gpt_model.forward(**data)
                loss = float16_to_fp32(loss)
                loss.backward(torch.ones_like(loss))
                output_tensors.append(loss)

            capture = {"outputs": output_tensors}
            for name, param in gpt_model.named_parameters():
                capture[name] = param.grad
            ref_captures.append(capture)
            gpt_model.zero_grad()
        assert gpt_models[0].embedding is not None
        assert gpt_models[1].embedding is not None
        if on_plans_built is not None:
            on_plans_built(schedule_plans)
        # run a2a overlap
        capture_0 = {"outputs": []}
        capture_1 = {"outputs": []}
        a2a_captures = [capture_0, capture_1]
        for i in range(microbatches):
            # 1st forward
            if i > 0:
                assert (
                    schedule_plans[0].pre_process is None
                ), "pre_process should be released after backward"
                schedule_plans[0] = gpt_models[0].build_schedule_plan(**datas[0])
                schedule_plans[1] = gpt_models[1].build_schedule_plan(**datas[1])
            f_input_0 = TransformerModelChunkSchedulePlan.run(schedule_plans[0], None)
            if on_forward_done is not None:
                on_forward_done(schedule_plans[0])
            capture_0["outputs"].append(f_input_0)
            # overlap
            b_grad_0, pre_backward_0 = _make_b_grad(
                f_input_0, late_pp_recv_streams, late_pp_recv_events, late_pp_recv_sleep_cycles
            )
            f_input_1 = TransformerModelChunkSchedulePlan.run(
                schedule_plans[1], schedule_plans[0], b_grad=b_grad_0, pre_backward=pre_backward_0
            )
            capture_1["outputs"].append(f_input_1)
            # last backward
            b_grad_1, pre_backward_1 = _make_b_grad(
                f_input_1, late_pp_recv_streams, late_pp_recv_events, late_pp_recv_sleep_cycles
            )
            TransformerModelChunkSchedulePlan.run(
                None, schedule_plans[1], b_grad=b_grad_1, pre_backward=pre_backward_1
            )
        for i in range(len(gpt_models)):
            for name, param in gpt_models[i].named_parameters():
                a2a_captures[i][name] = param.grad

        # compare results
        for i in range(len(ref_captures)):
            if reordered_sum_prefix is not None:
                for name in [n for n in ref_captures[i] if n.startswith(reordered_sum_prefix)]:
                    expected, actual = ref_captures[i].pop(name), a2a_captures[i].pop(name)
                    assert (actual is None) == (expected is None), name
                    if expected is not None:
                        diff = actual.float() - expected.float()
                        relative = diff.norm() / expected.float().norm().clamp_min(1e-12)
                        assert relative < 1e-2, (name, relative.item(), diff.abs().max().item())
            comp_res = compare_captures(ref_captures[i], a2a_captures[i], True, True)
            assert comp_res[0], f"[rank {torch.distributed.get_rank()}] {comp_res[1]}"

        # release resources is necessary, otherwise later testcases will oom
        for i in range(len(schedule_plans)):
            schedule_plans[i] = None
            ref_captures[i] = None
            a2a_captures[i] = None
            for k in datas[i]:
                datas[i][k] = None
            datas[i] = None
            gpt_models[i].zero_grad()
            gpt_models[i] = None
        gc.collect()
        torch.cuda.empty_cache()


def _chunk_extra_kwargs(extra_kwargs, chunk_kwargs, chunk_idx):
    """Config kwargs of one chunk: the shared ones plus ``chunk_kwargs[chunk_idx]``."""
    if chunk_kwargs is None:
        return extra_kwargs
    return {**extra_kwargs, **chunk_kwargs[chunk_idx]}


def capture_overlap_grads(layers, extra_kwargs, use_mtp_input_mask=False, chunk_kwargs=None):
    """Run the two-chunk 1F1B overlap pattern once; return one grad dict per chunk.

    Unlike ``run_two_chunk_parity`` this does not involve ``GPTModel.forward`` at all, so
    both sides of a comparison built on it travel the identical schedule. That matters for
    the embedding parameters: overlap-vs-reference does not agree on their gradients even
    with the feature under test disabled (which is why ``run_two_chunk_parity`` passes
    ``skip_embedding=True``), so a reference-based test cannot say anything about them.
    Overlap-vs-overlap can.
    """
    with deterministic_mode():
        gpt_models, schedule_plans, datas = [], [], []
        for chunk_idx, layer_num in enumerate(layers):
            config = get_test_config(
                num_layers=layer_num,
                extra_kwargs=_chunk_extra_kwargs(extra_kwargs, chunk_kwargs, chunk_idx),
            )
            gpt_model, schedule_plan, data = build_model(
                config, use_mtp_input_mask=use_mtp_input_mask
            )
            gpt_model.cuda()
            gpt_models.append(gpt_model)
            schedule_plans.append(schedule_plan)
            datas.append(data)

        f_input_0 = TransformerModelChunkSchedulePlan.run(schedule_plans[0], None)
        f_input_1 = TransformerModelChunkSchedulePlan.run(
            schedule_plans[1], schedule_plans[0], b_grad=torch.ones_like(f_input_0)
        )
        TransformerModelChunkSchedulePlan.run(
            None, schedule_plans[1], b_grad=torch.ones_like(f_input_1)
        )

        captures = []
        for gpt_model in gpt_models:
            captures.append(
                {
                    name: (param.grad.clone() if param.grad is not None else None)
                    for name, param in gpt_model.named_parameters()
                }
            )

        for i in range(len(gpt_models)):
            schedule_plans[i] = None
            for k in datas[i]:
                datas[i][k] = None
            datas[i] = None
            gpt_models[i].zero_grad()
            gpt_models[i] = None
        gc.collect()
        torch.cuda.empty_cache()
    return captures


def assert_segment_inputs_are_graph_free(plan):
    """Assert every segment input produced by a no_grad segment is a plain grad-tracking leaf.

    A segment's initial forward runs under ``no_grad``, but ``TransformerLayer`` runs its
    bias-dropout-add under ``torch.enable_grad``, so a layer can still return a boundary that
    carries a ``grad_fn`` - and with it the detached attention residual it was built from. That
    boundary is the next segment's retained input, so the graph would stay alive across the
    forward->backward gap; replay only needs a grad-tracking leaf. Two inputs are exempt: the
    first segment reads the ``pre_process`` output, which keeps its embedding graph on purpose,
    and a segment behind an eager layer (``block``) reads that layer's live graph.

    Returns how many boundaries were checked, so a caller can guard against a vacuous pass.
    """
    layers = plan._transformer_layers
    tails = {id(segment.layers[-1]) for segment in plan._recompute_segments}
    checked = 0
    for segment in plan._recompute_segments:
        head = layers.index(segment.layers[0])
        if head == 0 or id(layers[head - 1]) not in tails:
            continue
        boundary = segment.input_tensor
        assert boundary.grad_fn is None, (
            f"segment starting at layer {segment.start_index} retains an initial-forward "
            f"graph ({type(boundary.grad_fn).__name__}) as its input"
        )
        assert boundary.is_leaf and boundary.requires_grad, (
            f"segment starting at layer {segment.start_index} must retain a grad-tracking "
            "leaf as its input"
        )
        checked += 1
    return checked


def distinct_microbatch_data(data, microbatch, vocab_size=128):
    """Return ``data`` with token ids and labels that differ from every other microbatch's."""
    if microbatch == 0:
        return data
    generator = torch.Generator().manual_seed(1000 + microbatch)
    shape = data["input_ids"].shape
    input_ids = torch.randint(0, vocab_size, shape, generator=generator).cuda()
    labels = torch.randint(0, vocab_size, shape, generator=generator).cuda()
    return dict(data, input_ids=input_ids, labels=labels)


def run_same_model_1f1b(gpt_model, first_plan, datas):
    """Run the no-pipeline 1F1B order on ONE model; return each microbatch's output.

    F0 | F1 + B0 | F2 + B1 | ... | B(n-1), every plan built from ``gpt_model`` itself, so
    consecutive plans share the same layer modules, as in
    ``combined_1f1b_schedule_for_no_pipelining`` where ``f_model is b_model``.
    ``run_two_chunk_parity`` pairs two different models instead and drains both before the next
    round, so it cannot see a replay reading state that another microbatch's forward has since
    overwritten on the same modules. Grads accumulate in ``gpt_model``'s parameters.
    """
    plan = first_plan
    output = TransformerModelChunkSchedulePlan.run(plan, None)
    outputs = [output]
    for data in datas[1:]:
        next_plan = gpt_model.build_schedule_plan(**data)
        for f_layer, b_layer in zip(next_plan._transformer_layers, plan._transformer_layers):
            assert f_layer.layer is b_layer.layer, "paired plans must share their layer modules"
        output = TransformerModelChunkSchedulePlan.run(
            next_plan, plan, b_grad=torch.ones_like(outputs[-1])
        )
        outputs.append(output)
        plan = next_plan
    TransformerModelChunkSchedulePlan.run(None, plan, b_grad=torch.ones_like(outputs[-1]))
    return outputs


def capture_same_model_grads(
    layer_num, extra_kwargs, microbatches=4, use_mtp_input_mask=False, overlap=True
):
    """Run ``microbatches`` distinct microbatches through one model; return outputs and grads.

    ``overlap=True`` drives the overlap schedule through ``run_same_model_1f1b``;
    ``overlap=False`` runs ``GPTModel.forward`` / ``backward`` per microbatch instead. Each call
    builds its own model, so a reference never inherits state that a previous run left behind
    in the overlap model (FP8 scaling metadata in particular). ``deterministic_mode`` reseeds on
    entry, so two calls with the same arguments start from identical parameters.
    """
    with deterministic_mode():
        config = get_test_config(num_layers=layer_num, extra_kwargs=extra_kwargs)
        gpt_model, first_plan, data = build_model(config, use_mtp_input_mask=use_mtp_input_mask)
        gpt_model.cuda()
        datas = [distinct_microbatch_data(data, i) for i in range(microbatches)]

        if overlap:
            outputs = run_same_model_1f1b(gpt_model, first_plan, datas)
        else:
            outputs = []
            for micro_data in datas:
                loss = float16_to_fp32(gpt_model.forward(**micro_data))
                loss.backward(torch.ones_like(loss))
                outputs.append(loss)

        capture = {"outputs": outputs}
        for name, param in gpt_model.named_parameters():
            capture[name] = param.grad.clone() if param.grad is not None else None

        first_plan = datas = data = gpt_model = None
        gc.collect()
        torch.cuda.empty_cache()
    return capture


@pytest.mark.parametrize("recompute_method", ["uniform", "block"])
@pytest.mark.parametrize(
    "overlap_enabled,cuda_graph_impl,error_match",
    [
        (True, "none", None),
        (True, "local", "full recompute is only supported with full iteration CUDA graph"),
        (
            True,
            "transformer_engine",
            "full recompute is only supported with full iteration CUDA graph",
        ),
        (
            True,
            "full_iteration",
            "overlap_moe_expert_parallel_comm full recompute is not yet supported "
            "together with CUDA graphs",
        ),
        (False, "full_iteration", None),
    ],
)
def test_ep_a2a_full_recompute_cuda_graph_compatibility(
    recompute_method, overlap_enabled, cuda_graph_impl, error_match
):
    kwargs = dict(
        num_layers=1,
        hidden_size=128,
        num_attention_heads=4,
        num_moe_experts=2,
        expert_model_parallel_size=2,
        moe_token_dispatcher_type="alltoall",
        overlap_moe_expert_parallel_comm=overlap_enabled,
        bf16=True,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        recompute_granularity="full",
        recompute_method=recompute_method,
        recompute_num_layers=1,
        cuda_graph_impl=cuda_graph_impl,
    )
    if error_match is not None:
        with pytest.raises(AssertionError, match=error_match):
            TransformerConfig(**kwargs)
    else:
        config = TransformerConfig(**kwargs)
        assert config.cuda_graph_impl == cuda_graph_impl
        assert config.overlap_moe_expert_parallel_comm == overlap_enabled


@pytest.mark.parametrize("recompute_method", ["uniform", "block"])
@pytest.mark.parametrize(
    "overlap_enabled,recompute_granularity,paged_stash,error_match",
    [
        (
            True,
            "full",
            True,
            "overlap_moe_expert_parallel_comm full recompute is not yet supported "
            "together with moe_paged_stash",
        ),
        # Narrowly gated: dropping any one of the three conditions makes the config valid.
        (True, "full", False, None),
        (True, None, True, None),
        (False, "full", True, None),
    ],
)
def test_ep_a2a_full_recompute_paged_stash_compatibility(
    recompute_method, overlap_enabled, recompute_granularity, paged_stash, error_match
):
    """Overlap + full recompute + paged stash is rejected; any two of the three are accepted.

    The initial no_grad forward and the segment replay both commit a paged-stash group, but only
    the replay's has a backward, which the stash manager's bookkeeping cannot absorb. Everything
    but the three gated flags is a valid config, so the assertion under test is the only thing
    that can reject the first case.
    """
    kwargs = dict(
        num_layers=1,
        hidden_size=128,
        num_attention_heads=4,
        num_moe_experts=8,
        expert_model_parallel_size=2,
        moe_token_dispatcher_type="flex",
        moe_flex_dispatcher_backend="hybridep",
        moe_grouped_gemm=True,
        use_transformer_engine_op_fuser=True,
        moe_expert_rank_capacity_factor=1.5,
        moe_paged_stash=paged_stash,
        overlap_moe_expert_parallel_comm=overlap_enabled,
        bf16=True,
        attention_dropout=0.0,
        hidden_dropout=0.0,
    )
    if recompute_granularity is not None:
        kwargs.update(
            recompute_granularity=recompute_granularity,
            recompute_method=recompute_method,
            recompute_num_layers=1,
        )
    if error_match is not None:
        with pytest.raises(AssertionError, match=error_match):
            TransformerConfig(**kwargs)
    else:
        config = TransformerConfig(**kwargs)
        assert config.moe_paged_stash == paged_stash
        assert config.overlap_moe_expert_parallel_comm == overlap_enabled


@contextmanager
def model_parallel_context(tp_size=1):
    """Own a fixed parallel topology and its backend buffers for a test scope."""
    Utils.initialize_distributed()
    torch.cuda.synchronize()
    # Own NCCL EP state within this file; no preceding topology's buffers may survive.
    nccl_ep_release_context()
    fused_a2a.reset_hybrid_ep_buffer()
    fused_a2a._buffer = None
    # MCore clears NCCL references without unregistering groups from c10d. Own only
    # the groups created here so WORLD and groups from other test scopes survive.
    pg_map = torch.distributed.distributed_c10d._world.pg_map
    existing_groups = set(pg_map)
    try:
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=tp_size,
            pipeline_model_parallel_size=1,
            expert_model_parallel_size=4,
            expert_tensor_parallel_size=1,
        )
        set_streams()
        yield
    finally:
        torch.cuda.synchronize()
        gc.collect()
        fused_a2a.reset_hybrid_ep_buffer()
        fused_a2a._buffer = None
        nccl_ep_release_context()
        Utils.destroy_model_parallel()
        for group in reversed(list(pg_map)):
            if group not in existing_groups:
                torch.distributed.destroy_process_group(group)
        gc.collect()
        torch.cuda.empty_cache()
        assert set(pg_map) <= existing_groups, "test scope leaked distributed process groups"


class TestA2AOverlap:
    """
    Test class for all-to-all overlap optimization in transformer models.

    This class contains tests to verify that the all-to-all overlap optimization
    produces the same results as the reference implementation.
    """

    @pytest.fixture(scope="class", autouse=True)
    def model_parallel(self):
        # All parity cases use the same TP=1/EP=4 topology. Keep its process groups
        # and HybridEP runtime alive instead of rebuilding them for every case.
        with model_parallel_context():
            yield

    @pytest.fixture(autouse=True)
    def release_models(self):
        yield
        # Helpers have returned, so their last model/plan locals no longer pin cycles.
        torch.cuda.synchronize()
        gc.collect()
        # NCCL EP caches layer alignment process-wide: BF16 uses 0, FP8 uses 16/32.
        # Each case must bootstrap its own layout, even while its process groups persist.
        nccl_ep_release_context()
        torch.cuda.empty_cache()

    @pytest.mark.skipif(not is_te_min_version("1.9.0.dev0"), reason="Requires TE >= 1.9.0.dev0")
    @pytest.mark.parametrize("mtp_layers", [0, 1, 2])
    @pytest.mark.parametrize("dispatcher_type,flex_backend", get_valid_dispatcher_configs())
    @pytest.mark.parametrize("fp8_flag", get_valid_fp8_flags())
    @pytest.mark.parametrize("layers", [[2, 1], [1, 2], [1, 1]])
    def test_1f1b_schedule_model_chunk(
        self, mtp_layers, dispatcher_type, flex_backend, fp8_flag, layers
    ):
        """
        Verifies all-to-all overlap optimization in transformer layer produces
        the same results as the reference implementation.
        """
        # create TransformerConfig
        extra_kwargs = {}
        apply_flex_backend_kwargs(extra_kwargs, dispatcher_type, flex_backend)
        if fp8_flag is not None:
            extra_kwargs["fp8"] = fp8_flag[0]
            extra_kwargs["fp8_recipe"] = fp8_flag[1]
        if mtp_layers > 0:
            extra_kwargs["mtp_num_layers"] = mtp_layers
            extra_kwargs["mtp_loss_scaling_factor"] = 1.1
        run_two_chunk_parity(layers, extra_kwargs)

    @pytest.mark.skipif(not is_te_min_version("1.9.0.dev0"), reason="Requires TE >= 1.9.0.dev0")
    @pytest.mark.parametrize("mtp_layers", [0, 1])
    @pytest.mark.parametrize("layers", [[2, 1], [1, 2], [1, 1]])
    def test_1f1b_schedule_model_chunk_late_pp_recv(self, mtp_layers, layers):
        """A late backward pipeline receive is waited for before the gradient is read.

        The wait is issued on the comm stream only; the backward chunk must still be ordered
        after it on both streams.
        """
        extra_kwargs = {
            "moe_token_dispatcher_type": "alltoall",
            "overlap_moe_expert_parallel_comm": True,
        }
        if mtp_layers > 0:
            extra_kwargs["mtp_num_layers"] = mtp_layers
            extra_kwargs["mtp_loss_scaling_factor"] = 1.1
        streams = []
        run_two_chunk_parity(layers, extra_kwargs, late_pp_recv_streams=streams)
        assert len(streams) == 2, "pre_backward should run once per backward chunk"
        assert all(stream == get_comm_stream() for stream in streams)

    @pytest.mark.skipif(not is_te_min_version("1.9.0.dev0"), reason="Requires TE >= 1.9.0.dev0")
    def test_1f1b_schedule_late_pp_recv_overlap_intermediate_stage(self):
        """On a stage without the output layer, the paired forward pre-dispatch computation
        runs while a late backward pipeline receive is in flight.

        Each chunk has one MoE layer, so the backward chunk starts with combine backward and
        nothing on the compute stream waits for the gradient before the paired forward
        pre-dispatch computation. Gradients must stay bitwise identical to the reference.
        """
        extra_kwargs = {
            "moe_token_dispatcher_type": "alltoall",
            "overlap_moe_expert_parallel_comm": True,
        }
        fwd_done = []

        def time_paired_forward(schedule_plans):
            # Chunk 1's forward is the one paired with chunk 0's backward.
            node = schedule_plans[1].get_layer(0).pre_dispatch_computation
            forward = node.forward

            def timed_forward(*args, **kwargs):
                out = forward(*args, **kwargs)
                event = torch.cuda.Event(enable_timing=True)
                event.record(get_comp_stream())
                fwd_done.append(event)
                return out

            node.forward = timed_forward

        streams, recv_done = [], []
        run_two_chunk_parity(
            [1, 1],
            extra_kwargs,
            on_plans_built=time_paired_forward,
            late_pp_recv_streams=streams,
            late_pp_recv_events=recv_done,
            # ~50 ms at typical clocks: much longer than one small layer's forward.
            late_pp_recv_sleep_cycles=100_000_000,
            post_process=False,
        )
        torch.cuda.synchronize()
        assert len(fwd_done) == 1 and len(recv_done) == 2
        # Negative: the paired forward pre-dispatch finished before the gradient arrived.
        fwd_after_recv_ms = recv_done[0].elapsed_time(fwd_done[0])
        assert fwd_after_recv_ms < 0, fwd_after_recv_ms

    @staticmethod
    def _check_unpaired_layer_post_process(layers, extra_kwargs, expected_fill, chunk_kwargs=None):
        """Run the two-chunk 1F1B pattern with ep_overlap_unpaired_layer_post_process.

        ``expected_fill`` is ``(direction, layer_number)`` of the layer whose comm window
        must hold the post-process (``"f"``: a forward-only layer, ``"b"``: a backward-only
        layer), or None if no layer may get it (the usual order is kept).

        Checks that:
        - the post-process runs in exactly that layer, after its dispatch forward
          (forward-only layer) or its combine backward (backward-only layer), and before
          its MLP starts, so it overlaps with the EP communication in flight;
        - grads match the GPTModel.forward reference (layer parameters);
        - all grads, the output layer and embedding included, are bit-identical to the
          same schedule with the flag off.
        """
        on_kwargs = {**extra_kwargs, "ep_overlap_unpaired_layer_post_process": True}
        off_kwargs = {**extra_kwargs, "ep_overlap_unpaired_layer_post_process": False}

        layer_run = TransformerLayerSchedulePlan.run
        fills = []

        def spy_run(f_layer, b_layer, *args, fill_comm_window=None, **kwargs):
            if fill_comm_window is None:
                return layer_run(f_layer, b_layer, *args, **kwargs)
            layer = f_layer if f_layer is not None else b_layer
            log = []

            def record(name, fn):
                def wrapped(*a, **k):
                    log.append(name)
                    return fn(*a, **k)

                return wrapped

            if f_layer is not None:
                spied = [(layer.moe_dispatch, "forward", "comm"), (layer.mlp, "forward", "mlp")]
            else:
                spied = [(layer.moe_combine, "backward", "comm"), (layer.mlp, "backward", "mlp")]
            for node, method, name in spied:
                setattr(node, method, record(name, getattr(node, method)))

            def fill():
                log.append("fill")
                fill_comm_window()

            try:
                return layer_run(f_layer, b_layer, *args, fill_comm_window=fill, **kwargs)
            finally:
                for node, method, _ in spied:
                    delattr(node, method)
                direction = "f" if f_layer is not None else "b"
                fills.append((direction, layer.layer.layer_number, layer.has_ep_comm(), log))

        with mock.patch.object(TransformerLayerSchedulePlan, "run", staticmethod(spy_run)):
            run_two_chunk_parity(layers, on_kwargs, chunk_kwargs=chunk_kwargs)
            assert len(fills) == (1 if expected_fill is not None else 0), fills
            if expected_fill is not None:
                direction, layer_number, has_ep_comm, log = fills[0]
                assert (direction, layer_number) == expected_fill, fills
                assert has_ep_comm, fills
                # The comm node runs once, then the fill, then the MLP of the same layer.
                assert log == ["comm", "fill", "mlp"], log
            on = capture_overlap_grads(layers, on_kwargs, chunk_kwargs=chunk_kwargs)
        off = capture_overlap_grads(layers, off_kwargs, chunk_kwargs=chunk_kwargs)

        for i in range(len(on)):
            for name in ("output_layer.weight", "embedding.word_embeddings.weight"):
                assert on[i].get(name) is not None, f"chunk {i}: {name} grad not captured"
            comp_res = compare_captures(off[i], on[i], True, False)
            assert comp_res[0], f"[rank {torch.distributed.get_rank()}] chunk {i}: {comp_res[1]}"

    @pytest.mark.parametrize("mtp_layers", [0, 1])
    @pytest.mark.parametrize("dispatcher_type,flex_backend", get_valid_dispatcher_configs())
    @pytest.mark.parametrize("layers", [[2, 1], [1, 2], [3, 1], [1, 3], [1, 1]])
    def test_1f1b_schedule_model_chunk_unpaired_layer_post_process(
        self, mtp_layers, dispatcher_type, flex_backend, layers
    ):
        """Filling an unpaired layer's comm window with the other microbatch's post-process
        reorders the schedule only.

        Chunk 0 runs backward and chunk 1 forward in the overlapped step; both have the
        post-process. [2, 1]-style chunks make the forward chunk shorter, so its output-layer
        forward moves into the first unpaired backward layer (the highest unpaired index, as
        backward runs in reverse); [1, 2]-style chunks defer the backward chunk's
        output-layer backward into the first forward layer, which runs before the paired
        ones. Equal layer counts have no unpaired layer.
        """
        extra_kwargs = {"overlap_moe_expert_parallel_comm": True}
        apply_flex_backend_kwargs(extra_kwargs, dispatcher_type, flex_backend)
        if mtp_layers > 0:
            extra_kwargs["mtp_num_layers"] = mtp_layers
            extra_kwargs["mtp_loss_scaling_factor"] = 1.1
        b_layers, f_layers = layers
        if f_layers > b_layers:
            expected_fill = ("f", 1)
        elif b_layers > f_layers:
            expected_fill = ("b", b_layers - f_layers)
        else:
            expected_fill = None
        self._check_unpaired_layer_post_process(layers, extra_kwargs, expected_fill)

    @pytest.mark.parametrize("dispatcher_type,flex_backend", get_valid_dispatcher_configs())
    @pytest.mark.parametrize(
        "layers,moe_layer_freqs,expected_fill",
        [
            # Backward chunk MoE, dense, MoE and a one-layer forward chunk: layer 3 is paired,
            # layer 2 (dense) runs first unpaired but has no combine, so layer 1 gets the fill.
            ([3, 1], [[1, 0, 1], [1]], ("b", 1)),
            # Backward chunk dense, MoE, MoE: layer 2 runs first unpaired and gets the fill.
            ([3, 1], [[0, 1, 1], [1]], ("b", 2)),
            # The unpaired backward layers are dense: the usual order, no fill.
            ([3, 1], [[0, 0, 1], [1]], None),
            # Forward chunk dense, MoE, MoE: forward layers 1-2 run before the paired one,
            # layer 1 is dense, so layer 2 gets the fill.
            ([1, 3], [[1], [0, 1, 1]], ("f", 2)),
            # The forward layers that can run unpaired first are dense: the usual order.
            ([1, 3], [[1], [0, 0, 1]], None),
        ],
    )
    def test_1f1b_schedule_model_chunk_unpaired_layer_post_process_mixed_dense_moe(
        self, dispatcher_type, flex_backend, layers, moe_layer_freqs, expected_fill
    ):
        """The post-process goes to the first unpaired layer with real EP communication;
        a dense layer (no-op dispatch/combine) is skipped, and with no such layer the usual
        order is kept."""
        extra_kwargs = {"overlap_moe_expert_parallel_comm": True}
        apply_flex_backend_kwargs(extra_kwargs, dispatcher_type, flex_backend)
        chunk_kwargs = [{"moe_layer_freq": freq} for freq in moe_layer_freqs]
        self._check_unpaired_layer_post_process(
            layers, extra_kwargs, expected_fill, chunk_kwargs=chunk_kwargs
        )

    @pytest.mark.skipif(not is_te_min_version("1.9.0.dev0"), reason="Requires TE >= 1.9.0.dev0")
    @pytest.mark.parametrize("dispatcher_type,flex_backend", get_valid_dispatcher_configs())
    def test_1f1b_schedule_model_chunk_multi_mtp_multi_microbatch(
        self, dispatcher_type, flex_backend
    ):
        """Two MTP depths over four microbatches.

        Each non-last depth hands a detached copy of its output to the last depth's
        torch.cat and adds the loss-side gradient back in its own backward. Rebuilding the
        plans every round must not carry those copies, or their gradients, into the next
        microbatch.
        """
        extra_kwargs = {"mtp_num_layers": 2, "mtp_loss_scaling_factor": 1.1}
        apply_flex_backend_kwargs(extra_kwargs, dispatcher_type, flex_backend)
        run_two_chunk_parity([2, 1], extra_kwargs, microbatches=4)

    @pytest.mark.skipif(not is_te_min_version("1.9.0.dev0"), reason="Requires TE >= 1.9.0.dev0")
    @pytest.mark.parametrize("mtp_layers", [2, 3])
    @pytest.mark.parametrize("dispatcher_type,flex_backend", get_valid_dispatcher_configs())
    def test_1f1b_schedule_model_chunk_repeated_mtp_layer(
        self, mtp_layers, dispatcher_type, flex_backend
    ):
        """One shared MTP layer runs every depth through its own layer plan.

        As in MultiTokenPredictionBlock.forward, each depth adds its gradients into the
        shared layer, over several rebuilt microbatches.
        """
        extra_kwargs = {
            "mtp_num_layers": mtp_layers,
            "mtp_loss_scaling_factor": 1.1,
            "mtp_use_repeated_layer": True,
        }
        apply_flex_backend_kwargs(extra_kwargs, dispatcher_type, flex_backend)

        def one_plan_per_depth(schedule_plans):
            for plan in schedule_plans:
                depth_plans = [
                    plan.get_layer(i) for i in range(plan._num_decoder_layers, plan.num_layers())
                ]
                assert len(depth_plans) == mtp_layers
                assert len({id(depth_plan.layer) for depth_plan in depth_plans}) == 1

        run_two_chunk_parity(
            [2, 1],
            extra_kwargs,
            microbatches=2,
            on_plans_built=one_plan_per_depth,
            reordered_sum_prefix="mtp.layers.0.",
        )

    def _run_full_recompute_parity(
        self,
        mtp_layers,
        dispatcher_type,
        flex_backend,
        fp8_flag,
        recompute_method,
        recompute_num_layers,
        microbatches=1,
    ):
        """Layer-level full recompute matches the non-overlap reference, which checkpoints
        through checkpointed_forward / MTP _checkpointed_forward with the same config.
        """
        if mtp_layers > 0 and not (recompute_method == "uniform" and recompute_num_layers == 1):
            # Otherwise the non-overlap reference warns and skips MTP recompute, so the
            # two paths are not comparable.
            pytest.skip("MTP recompute requires recompute_method='uniform' with num_layers=1")

        extra_kwargs = {
            "recompute_granularity": "full",
            "recompute_method": recompute_method,
            "recompute_num_layers": recompute_num_layers,
        }
        apply_flex_backend_kwargs(extra_kwargs, dispatcher_type, flex_backend)
        if fp8_flag is not None:
            extra_kwargs["fp8"] = fp8_flag[0]
            extra_kwargs["fp8_recipe"] = fp8_flag[1]
        if mtp_layers > 0:
            extra_kwargs["mtp_num_layers"] = mtp_layers
            extra_kwargs["mtp_loss_scaling_factor"] = 1.1

        def assert_segments_were_built(schedule_plans):
            # Guard against degrading into the plain overlap test.
            for plan in schedule_plans:
                assert len(plan._recompute_segments) > 0, "no recompute segments were built"

        def assert_activations_were_released(plan):
            # The point of the feature: after the chunk forward a recomputed layer holds
            # no activation and only its segment's input survives. Gradient parity alone
            # cannot catch a regression here - recompute is numerically transparent, so a
            # segment that quietly kept its graph would still compare equal. Re-checked
            # every microbatch, since the plans are rebuilt each round.
            assert len(plan._recompute_segments) > 0, "no recompute segments were built"
            for segment in plan._recompute_segments:
                assert segment.input_tensor is not None, "segment input was not retained"
                for layer in segment.layers:
                    for node in layer._iter_recomputed_nodes():
                        assert (
                            node._output_edges is None
                        ), f"{node.name} kept its forward graph edge"
                        assert node.inputs is None, f"{node.name} kept its forward inputs"
            # What survives the gap is the segment input alone, not the graph that built it.
            assert_segment_inputs_are_graph_free(plan)

        run_two_chunk_parity(
            [3, 2],
            extra_kwargs,
            microbatches=microbatches,
            on_plans_built=assert_segments_were_built,
            on_forward_done=assert_activations_were_released,
        )

    @pytest.mark.skipif(not is_te_min_version("1.9.0.dev0"), reason="Requires TE >= 1.9.0.dev0")
    @pytest.mark.parametrize("mtp_layers", [0, 1])
    @pytest.mark.parametrize("dispatcher_type,flex_backend", get_valid_dispatcher_configs())
    @pytest.mark.parametrize("fp8_flag", get_valid_fp8_flags())
    @pytest.mark.parametrize(
        "recompute_method,recompute_num_layers",
        [
            ("uniform", 1),
            ("uniform", 2),
            # 'block' leaves trailing layers eager, pinning the recomputed -> eager
            # hand-off: n=1 keeps layers 1.. eager, n=3 recomputes the whole decoder.
            ("block", 1),
            ("block", 3),
        ],
    )
    def test_1f1b_schedule_model_chunk_full_recompute(
        self,
        mtp_layers,
        dispatcher_type,
        flex_backend,
        fp8_flag,
        recompute_method,
        recompute_num_layers,
    ):
        """Full segmentation matrix, one microbatch."""
        self._run_full_recompute_parity(
            mtp_layers,
            dispatcher_type,
            flex_backend,
            fp8_flag,
            recompute_method,
            recompute_num_layers,
        )

    @pytest.mark.skipif(not is_te_min_version("1.9.0.dev0"), reason="Requires TE >= 1.9.0.dev0")
    @pytest.mark.parametrize("mtp_layers", [0, 1])
    @pytest.mark.parametrize("dispatcher_type,flex_backend", get_valid_dispatcher_configs())
    @pytest.mark.parametrize("fp8_flag", get_valid_fp8_flags())
    @pytest.mark.parametrize(
        "recompute_method,recompute_num_layers", [("uniform", 1), ("block", 1)]
    )
    def test_1f1b_schedule_model_chunk_full_recompute_multi_microbatch(
        self,
        mtp_layers,
        dispatcher_type,
        flex_backend,
        fp8_flag,
        recompute_method,
        recompute_num_layers,
    ):
        """Same parity, but over four microbatches, as in a real 1F1B steady state.

        One microbatch never runs the same modules through forward -> recompute ->
        backward twice, so it cannot catch state that the replay leaves behind and the
        next microbatch then reads: FP8 scaling metadata, the segments' RNG snapshots, or
        a node whose ``forward_no_grad`` was not restored. Grads are accumulated across
        the four microbatches on both paths and compared bitwise, so any per-round drift
        shows up. The segmentation axis is trimmed to one segment-per-layer case and one
        recomputed -> eager hand-off case; the matrix above covers the rest at
        ``microbatches=1``.
        """
        self._run_full_recompute_parity(
            mtp_layers,
            dispatcher_type,
            flex_backend,
            fp8_flag,
            recompute_method,
            recompute_num_layers,
            microbatches=4,
        )

    @pytest.mark.skipif(not is_te_min_version("1.9.0.dev0"), reason="Requires TE >= 1.9.0.dev0")
    @pytest.mark.parametrize("dispatcher_type,flex_backend", get_valid_dispatcher_configs())
    def test_full_recompute_preserves_mtp_input_mask(self, dispatcher_type, flex_backend):
        """Full recompute is transparent to MTP's input mask.

        ``mtp_input_mask`` is a mutable chunk-state field: MTP's ``_shift_and_embed`` rolls
        it together with ``input_ids`` (one concatenated roll, so CP does a single boundary
        exchange) and writes both back. A segment snapshot that omits it lets the replay
        roll an already-rolled mask, shifting it one position against ``input_ids``, and the
        mask then drives
        ``torch.where(valid, decoder_input, decoder_input.detach())`` -- so the detached
        embedding rows are the wrong ones.

        That damage is confined to the embedding gradients: masking never changes a forward
        value, so outputs and every non-embedding parameter still agree. The comparison is
        therefore overlap-with-recompute against overlap-without-recompute, both through
        ``capture_overlap_grads``, rather than against ``GPTModel.forward`` -- the reference
        path does not agree with the overlap path on embedding gradients even without
        recompute, so it cannot arbitrate this.

        The mask's False holes are deliberately not symmetric under a one-position shift;
        otherwise an over-rolled mask would still select the same rows and pass.
        """
        base_kwargs = {"mtp_num_layers": 1, "mtp_loss_scaling_factor": 1.1}
        apply_flex_backend_kwargs(base_kwargs, dispatcher_type, flex_backend)
        recompute_kwargs = dict(
            base_kwargs,
            recompute_granularity="full",
            recompute_method="uniform",
            recompute_num_layers=1,
        )

        eager = capture_overlap_grads([2, 1], base_kwargs, use_mtp_input_mask=True)
        recomputed = capture_overlap_grads([2, 1], recompute_kwargs, use_mtp_input_mask=True)

        for i in range(len(eager)):
            assert "embedding.word_embeddings.weight" in eager[i], "embedding grad not captured"
            comp_res = compare_captures(eager[i], recomputed[i], True, False)
            assert comp_res[0], f"[rank {torch.distributed.get_rank()}] chunk {i}: {comp_res[1]}"

    @pytest.mark.skipif(not is_te_min_version("1.9.0.dev0"), reason="Requires TE >= 1.9.0.dev0")
    @pytest.mark.parametrize("recompute_num_layers,boundaries", [(1, 2), (2, 1)])
    def test_full_recompute_segment_boundaries_are_graph_free(
        self, recompute_num_layers, boundaries
    ):
        """What a segment retains across the forward->backward gap is a plain leaf.

        Three MoE layers: ``uniform`` with n=1 gives three one-layer segments, two of whose
        inputs come out of a no_grad layer; with n=2 the segments are [L0, L1] and [L2], and
        one does. ``assert_segment_inputs_are_graph_free`` explains why the no_grad forward
        alone does not guarantee that.
        """
        extra_kwargs = {
            "recompute_granularity": "full",
            "recompute_method": "uniform",
            "recompute_num_layers": recompute_num_layers,
        }
        # The overlap schedule only runs on the alltoall/flex dispatchers, not the default one.
        apply_flex_backend_kwargs(extra_kwargs, "alltoall", None)
        with deterministic_mode():
            config = get_test_config(num_layers=3, extra_kwargs=extra_kwargs)
            gpt_model, plan, _ = build_model(config)
            gpt_model.cuda()
            TransformerModelChunkSchedulePlan.run(plan, None)
            assert assert_segment_inputs_are_graph_free(plan) == boundaries
            plan = gpt_model = None
            gc.collect()
            torch.cuda.empty_cache()

    @pytest.mark.skipif(not is_te_min_version("1.9.0.dev0"), reason="Requires TE >= 1.9.0.dev0")
    @pytest.mark.parametrize("dispatcher_type,flex_backend", get_valid_dispatcher_configs())
    @pytest.mark.parametrize("fp8_flag", get_valid_fp8_flags())
    @pytest.mark.parametrize(
        "mtp_layers,recompute_method,recompute_num_layers",
        [(0, "uniform", 2), (0, "block", 1), (1, "uniform", 1)],
    )
    def test_full_recompute_same_model_steady_state(
        self,
        dispatcher_type,
        flex_backend,
        fp8_flag,
        mtp_layers,
        recompute_method,
        recompute_num_layers,
    ):
        """Full recompute holds when every microbatch runs through the same layer modules.

        ``combined_1f1b_schedule_for_no_pipelining`` passes one model as both ``f_model`` and
        ``b_model``, so microbatch N+1's forward - and then N+2's - interleaves with microbatch
        N's backward and segment replay on the very same modules. The two-chunk parity cases pair
        two different models, so none of them can see a replay that reads state another
        microbatch's forward has since overwritten. Four microbatches with distinct inputs run
        through one model in that order; the accumulated grads are compared bitwise against an
        independently built model with identical weights running ``GPTModel.forward`` on the
        same inputs. Segmentation: ``uniform``/2 (a multi-layer segment), ``block``/1 (a
        recomputed -> eager hand-off) and ``uniform``/1 with MTP, which also runs with an
        ``mtp_input_mask`` against the eager overlap path.
        """
        extra_kwargs = {
            "recompute_granularity": "full",
            "recompute_method": recompute_method,
            "recompute_num_layers": recompute_num_layers,
        }
        apply_flex_backend_kwargs(extra_kwargs, dispatcher_type, flex_backend)
        if fp8_flag is not None:
            extra_kwargs["fp8"] = fp8_flag[0]
            extra_kwargs["fp8_recipe"] = fp8_flag[1]
        if mtp_layers > 0:
            extra_kwargs["mtp_num_layers"] = mtp_layers
            extra_kwargs["mtp_loss_scaling_factor"] = 1.1

        # Against the reference without a mask: with one, the overlap schedule and
        # GPTModel.forward already disagree on MTP grads when recompute is off.
        reference = capture_same_model_grads(3, extra_kwargs, overlap=False)
        recomputed = capture_same_model_grads(3, extra_kwargs)
        comp_res = compare_captures(reference, recomputed, True, True)
        assert comp_res[0], f"[rank {torch.distributed.get_rank()}] {comp_res[1]}"

        if mtp_layers > 0:
            # The mask's asymmetric holes only matter once MTP rolls it together with input_ids,
            # and its embedding rows are arbitrated overlap against overlap: the reference path
            # does not agree with the overlap one there even without recompute.
            eager_kwargs = {k: v for k, v in extra_kwargs.items() if not k.startswith("recompute_")}
            eager = capture_same_model_grads(3, eager_kwargs, use_mtp_input_mask=True)
            recomputed = capture_same_model_grads(3, extra_kwargs, use_mtp_input_mask=True)
            assert "embedding.word_embeddings.weight" in eager, "embedding grad not captured"
            comp_res = compare_captures(eager, recomputed, True, False)
            assert comp_res[0], f"[rank {torch.distributed.get_rank()}] {comp_res[1]}"


class TestA2AOverlapPaddingMask:
    """Padding-mask parity owns its topology because this matrix varies TP size."""

    @pytest.fixture(scope="class", params=[1, 2, 4, 8])
    def tp_size(self, request):
        return request.param

    @pytest.fixture(scope="class", autouse=True)
    def model_parallel(self, tp_size):
        with model_parallel_context(tp_size):
            yield

    @pytest.fixture(autouse=True)
    def release_models(self):
        yield
        torch.cuda.synchronize()
        gc.collect()
        nccl_ep_release_context()
        torch.cuda.empty_cache()

    @pytest.mark.skipif(not is_te_min_version("1.9.0.dev0"), reason="Requires TE >= 1.9.0.dev0")
    @pytest.mark.parametrize("dispatcher_type,flex_backend", get_valid_dispatcher_configs())
    @pytest.mark.parametrize("layers", [[2, 1], [1, 1]])
    def test_1f1b_schedule_model_chunk_with_padding_mask(
        self, dispatcher_type, flex_backend, layers, tp_size
    ):
        """
        Verifies all-to-all overlap optimization with padding_mask produces
        the same results as the reference implementation with various TP/EP/CP combinations.
        """
        # create TransformerConfig
        extra_kwargs = {"tensor_model_parallel_size": tp_size, "sequence_parallel": tp_size > 1}
        apply_flex_backend_kwargs(extra_kwargs, dispatcher_type, flex_backend)
        run_two_chunk_parity(layers, extra_kwargs, use_padding_mask=True)
