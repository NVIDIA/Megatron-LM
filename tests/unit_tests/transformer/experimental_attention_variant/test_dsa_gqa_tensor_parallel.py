# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Dynamic DSA-over-GQA inference across parallel layouts and in MXFP8.

A small hybrid model is saved at TP1 and loaded in a parallel layout: TP2 (with and without
sequence parallelism; one KV group replicated on both ranks, eight query heads a rank), and with
MoE layers TP = ETP = 2 with sequence parallelism (TP collectives on NVLS or NCCL) or EP = 2 over
two data-parallel replicas (NVLS or NCCL dispatcher; both serving, or one idle and joining with
dummy forwards). Each layout serves requests through the dynamic engine and must reproduce TP1's
greedy tokens and log-probs: teacher-forced prompt log-probs, which cover prefill (prompts longer
than the indexer top-k), and generated ones, which cover decode and mixed decode/prefill steps,
eager and in CUDA graphs. The same model with MXFP8 GEMMs must stay within MXFP8's error of BF16.
"""

import types
import warnings
from dataclasses import astuple, dataclass

import pytest
import torch

from megatron.core import dist_checkpointing, parallel_state
from megatron.core.activations import squared_relu
from megatron.core.fp8_utils import get_fp8_context
from megatron.core.inference import utils as inference_utils
from megatron.core.inference.config import InferenceConfig
from megatron.core.inference.contexts import DynamicInferenceContext
from megatron.core.inference.engines import DynamicInferenceEngine
from megatron.core.inference.inference_request import DynamicInferenceRequest
from megatron.core.inference.model_inference_wrappers.gpt.gpt_inference_wrapper import (
    GPTInferenceWrapper,
)
from megatron.core.inference.moe import fused_moe
from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor
from megatron.core.inference.quantization.utils import quantize_model_to_mxfp8
from megatron.core.inference.sampling_params import SamplingParams
from megatron.core.inference.symmetric_memory import SymmetricMemoryManager
from megatron.core.inference.text_generation_controllers.text_generation_controller import (
    TextGenerationController,
)
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.tensor_parallel import inference_layers
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.cuda_graphs import delete_cuda_graphs
from megatron.core.transformer.enums import InferenceCudaGraphScope
from megatron.core.transformer.experimental_attention_variant import dsa_gqa_flashinfer
from megatron.core.transformer.experimental_attention_variant.dsa_layer_specs import (
    dsa_inference_stack_spec,
    dsa_stack_spec,
)
from megatron.core.transformer.moe.token_dispatcher_inference import NVLSAllGatherVDispatcher
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import Utils

VOCAB_SIZE = 1024
TOPK = 512
# Two prompts start together; the third arrives during their decode (a mixed step). Two of the
# three are longer than the top-k, so sparse selection matters in prefill and decode.
FIRST_PROMPTS = (600, 37)
LATE_PROMPT = 1100
GENERATE = 6
CUDA_GRAPH_MAX_TOKENS = 256
# Fraction of prompt tokens of an MoE model whose log-prob may exceed the budget (router near-ties).
MOE_OUTLIERS = 0.005

pytestmark = [
    pytest.mark.launch_on_gb200,
    pytest.mark.skipif(
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
        reason="Dynamic DSA-over-GQA inference requires SM100/SM103",
    ),
    pytest.mark.skipif(Utils.world_size < 2, reason="Tensor parallelism needs two ranks"),
]


@dataclass(frozen=True)
class Layout:
    """A model-parallel layout of the test model.

    ``moe`` models put MoE layers between the DSA layers and use the inference-optimized layers;
    ``nvls`` selects their NVLS collectives for TP (off: NCCL), and ``dispatcher`` their EP token
    dispatcher. With ``idle_ep_rank`` the second rank of each EP group serves no request and
    joins the first's steps with dummy forwards; otherwise EP ranks split the requests. ``mtp``
    adds an MTP head (one repeated attention layer) that drafts two tokens per step; with
    ``accept_drafts`` the main and MTP logits favor token 0, so drafts are accepted and the MTP
    commit forward refreshes their KV (randomly initialized heads otherwise reject every draft).
    """

    tp: int = 1
    sequence_parallel: bool = False
    moe: bool = False
    ep: int = 1
    etp: int = 1
    nvls: bool = True
    dispatcher: str = "nvls"
    idle_ep_rank: bool = False
    mtp: bool = False
    accept_drafts: bool = False


def _config(
    layout: Layout,
    cuda_graphs: bool,
    mxfp8: bool = False,
    *,
    dsa_kernel_backend: str = "min-memory-triton",
    dsa_indexer_use_sparse_loss: bool = False,
    dsa_fwd_use_dense_attn: bool = False,
    topk: int = TOPK,
) -> TransformerConfig:
    moe = {}
    if layout.moe:
        moe = dict(
            transformer_impl="inference_optimized",
            num_moe_experts=4,
            moe_router_topk=2,
            moe_ffn_hidden_size=512,
            moe_router_dtype="fp32",
            activation_func=squared_relu,  # An activation the inference grouped GEMMs fuse.
            moe_token_dispatcher_type="alltoall",
            inference_grouped_gemm_backend="torch",
            inference_moe_token_dispatcher_type=layout.dispatcher,
            inference_disable_triton_nvls_kernels=not layout.nvls,
            expert_model_parallel_size=layout.ep,
            expert_tensor_parallel_size=layout.etp,
        )
    if layout.mtp:
        moe.update(mtp_num_layers=1, mtp_use_repeated_layer=True)
    if mxfp8:
        # MXFP8 GEMMs with MXFP8 parameter storage (--fp8-param-gather).
        moe.update(fp8="e4m3", fp8_recipe="mxfp8", fp8_param=True)
    config = TransformerConfig(
        num_layers=4,
        hidden_size=512,
        ffn_hidden_size=1024,
        num_attention_heads=16,
        num_query_groups=1,
        kv_channels=128,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        bf16=True,
        normalization="RMSNorm",
        add_bias_linear=False,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        is_hybrid_model=True,
        use_cpu_initialization=True,
        tensor_model_parallel_size=layout.tp,
        sequence_parallel=layout.sequence_parallel,
        inference_rng_tracker=True,
        cuda_graph_impl="local" if cuda_graphs else "none",
        inference_cuda_graph_scope=(
            InferenceCudaGraphScope.block if cuda_graphs else InferenceCudaGraphScope.none
        ),
        experimental_attention_variant="dsa",
        dsa_kernel_backend=dsa_kernel_backend,
        dsa_indexer_mode="simplified",
        dsa_indexer_n_heads=1,
        dsa_indexer_head_dim=128,
        dsa_indexer_topk=topk,
        dsa_indexer_loss_coeff=0.1,
        dsa_indexer_use_sparse_loss=dsa_indexer_use_sparse_loss,
        dsa_fwd_use_dense_attn=dsa_fwd_use_dense_attn,
        **moe,
    )
    # The model-wide RoPE settings that argument_utils passes to the indexer.
    config.rope_type = "rope"
    config.rotary_base = 10000
    config.rotary_percent = 1.0
    return config


def _model(config: TransformerConfig) -> HybridModel:
    optimized = config.transformer_impl == "inference_optimized"
    with get_fp8_context(config, is_init=True):
        model = HybridModel(
            config=config,
            hybrid_stack_spec=dsa_inference_stack_spec if optimized else dsa_stack_spec,
            vocab_size=VOCAB_SIZE,
            max_sequence_length=2048,
            hybrid_layer_pattern=("*E*-" if config.num_moe_experts else "*-*-")
            + ("/*-" if config.mtp_num_layers else ""),
            # The MTP draft KV cache takes no positional embedding; the indexer keeps its RoPE.
            position_embedding_type="none" if config.mtp_num_layers else "rope",
            rotary_base=10000,
            rotary_percent=1.0,
        ).cuda()
    if not config.fp8_param:
        for param in model.parameters():
            param.data = param.data.to(torch.bfloat16)
    return model.eval()


def _release_inference_buffers():
    """Drop CUDA graphs, the NVLS/symmetric-memory buffers registered on the current groups (they
    must not outlive them; no-ops when unused) and the MoE layer cache, which is built once from
    the first model a process serves."""
    delete_cuda_graphs()
    NVLSAllGatherVDispatcher._delete_buffers()
    SymmetricMemoryManager.destroy()
    inference_utils.moe_layer_cache = None
    inference_utils._moe_metadata_sync_initialized = False


@pytest.fixture(autouse=True)
def release_inference_buffers():
    yield
    _release_inference_buffers()


def _favor_token_zero(controller):
    """Add a large logit to token 0 in the main and MTP forwards' logits, so every draft is
    accepted; the attention, KV and commit paths still run for real. Under TP the logits may be
    vocab-parallel, where token 0 is on TP rank 0."""
    model = controller.inference_wrapped_model.model
    unwrapped = controller._unwrapped_model
    forward, mtp_step = model.forward, unwrapped.compute_mtp_single_step
    holds_token_zero = parallel_state.get_tensor_model_parallel_rank() == 0

    def favor(logits):
        if logits is not None and (logits.size(-1) == VOCAB_SIZE or holds_token_zero):
            logits[..., 0] += 100.0
        return logits

    model.forward = lambda *args, **kwargs: favor(forward(*args, **kwargs))

    def favored_mtp_step(*args, **kwargs):
        hidden_states, logits = mtp_step(*args, **kwargs)
        return hidden_states, favor(logits)

    unwrapped.compute_mtp_single_step = favored_mtp_step


def _owned(layout: Layout, request_id: int) -> bool:
    """Whether this rank serves the request (EP ranks are separate data-parallel replicas)."""
    if layout.ep == 1:
        return True
    ep_rank = parallel_state.get_expert_model_parallel_rank()
    return ep_rank == 0 if layout.idle_ep_rank else request_id % layout.ep == ep_rank


@torch.inference_mode()
def _serve(model, config, prompts, dsa_backend, cuda_graphs, layout=Layout()):
    """Serve this rank's prompts greedily; returns {request_id: request}.

    The first two prompts start together and the third arrives two steps later, during their
    decode. EP ranks step together: a rank without work joins with a dummy forward, as the
    engine loop does.
    """
    context = DynamicInferenceContext(
        model_config=config,
        inference_config=InferenceConfig(
            max_sequence_length=2048,
            max_requests=8,
            max_tokens=2048,
            block_size_tokens=256,
            buffer_size_gb=0.2,
            unified_memory_level=0,
            num_cuda_graphs=4 if cuda_graphs else None,
            cuda_graph_max_tokens=CUDA_GRAPH_MAX_TOKENS,
            materialize_only_last_token_logits=False,
            use_flashinfer_fused_rope=False,
            dsa_backend=dsa_backend,
            num_speculative_tokens=2 if layout.mtp else 0,
        ),
    )
    assert context.enable_mtp_kv_cache == layout.mtp
    controller = TextGenerationController(
        inference_wrapped_model=GPTInferenceWrapper(model, context),
        tokenizer=types.SimpleNamespace(
            vocab_size=VOCAB_SIZE, detokenize=lambda tokens, **kwargs: str(tokens[0])
        ),
    )
    if layout.accept_drafts:
        _favor_token_zero(controller)
    delete_cuda_graphs()
    engine = DynamicInferenceEngine(controller, context)

    def add(request_id):
        if not _owned(layout, request_id):
            return
        engine._add_request(
            DynamicInferenceRequest(
                request_id=request_id,
                prompt_tokens=prompts[request_id],
                sampling_params=SamplingParams(
                    num_tokens_to_generate=GENERATE,
                    termination_id=-1,
                    top_k=1,
                    return_log_probs=True,
                    top_n_logprobs=2,
                ),
            )
        )

    finished, graphed_steps, dummy_steps, step = {}, [], 0, 0
    for request_id in range(len(FIRST_PROMPTS)):
        add(request_id)
    while True:
        if step == 2:
            add(len(FIRST_PROMPTS))  # Prefilled in a step that also decodes the first two.
        work = torch.tensor([int(engine.has_unfinished_requests())], device="cuda")
        if layout.ep > 1:
            torch.distributed.all_reduce(
                work,
                op=torch.distributed.ReduceOp.MAX,
                group=parallel_state.get_expert_model_parallel_group(),
            )
        if not work.item() and step > 2:
            break
        if engine.has_unfinished_requests():
            for request in engine.step_modern()["finished_requests"]:
                finished[request.request_id] = request
            graphed_steps.append(context.using_cuda_graph_this_step())
        elif work.item():
            controller.dummy_forward()  # Join the EP peers' step.
            dummy_steps += 1
        step += 1
    if layout.mtp:
        accepted = int(engine._spec_tokens_accepted_per_pos.sum())
        print(
            f"{layout}: accepted {accepted} of "
            f"{int(engine._spec_tokens_proposed_per_pos.sum())} drafts"
        )
        assert accepted > 0 or not (layout.accept_drafts and finished)
    _release_inference_buffers()
    owned = [i for i in range(len(prompts)) if _owned(layout, i)]
    assert sorted(finished) == owned
    if owned:
        # Decode steps replay CUDA graphs; prefills longer than the graphs' tokens run eagerly.
        assert any(graphed_steps) == cuda_graphs, graphed_steps
        if any(len(prompts[i]) > CUDA_GRAPH_MAX_TOKENS for i in owned):
            assert not all(graphed_steps), graphed_steps
    else:
        assert dummy_steps > 0
    return finished


def _prompts():
    generator = torch.Generator().manual_seed(7)
    return [
        torch.randint(VOCAB_SIZE, (length,), generator=generator)
        for length in (*FIRST_PROMPTS, LATE_PROMPT)
    ]


def _assert_matches(
    reference, actual, label, mean_budget=1e-2, max_budget=0.1, outlier_fraction=0.0
):
    """``actual``'s tokens and log-probs match ``reference``'s on every request ``actual``
    served; a token may flip only at a near-tie of the reference's top two. With MoE layers up
    to ``outlier_fraction`` of the prompt tokens may exceed ``max_budget`` (below 1): a near-tie
    in the router sends such a token to another expert."""
    prompt_deltas, generated_deltas = [], []
    for request_id, served in actual.items():
        expected = reference[request_id]
        prompt_deltas.append(
            (torch.tensor(served.prompt_log_probs) - torch.tensor(expected.prompt_log_probs)).abs()
        )
        assert len(served.generated_tokens) == len(expected.generated_tokens) == GENERATE
        for step, (token, served_token) in enumerate(
            zip(expected.generated_tokens, served.generated_tokens)
        ):
            if served_token != token:
                # Later tokens then follow a different history.
                top = sorted(expected.generated_top_n_logprobs[step].values(), reverse=True)
                assert top[0] - top[1] < 2 * max_budget, (
                    f"{label}: request {request_id} step {step} picked {served_token}, the "
                    f"reference {token} with top-2 log-probs {top}."
                )
                break
            generated_deltas.append(
                abs(served.generated_log_probs[step] - expected.generated_log_probs[step])
            )
    if not actual:
        return
    prompt_deltas = torch.cat(prompt_deltas)
    generated_deltas = torch.tensor(generated_deltas)
    over = int((prompt_deltas >= max_budget).sum())
    print(
        f"{label}: prompt mean {prompt_deltas.mean():.2e} max {prompt_deltas.max():.2e} "
        f"over budget {over}/{prompt_deltas.numel()}; generated {generated_deltas.numel()} "
        f"tokens, max {generated_deltas.max():.2e}"
    )
    assert prompt_deltas.mean() < mean_budget and prompt_deltas.max() < 1
    assert over <= outlier_fraction * prompt_deltas.numel()
    assert generated_deltas.numel() >= len(actual)
    assert generated_deltas.max() < max_budget


def _skip_without_backend(dsa_backend):
    pytest.importorskip("cutlass.cute")
    if dsa_backend == "flashinfer" and not dsa_gqa_flashinfer.HAVE_FLASHINFER_DSA:
        pytest.skip("FlashInfer's DSA kernels are not installed")


DENSE_TP2 = Layout(tp=2, sequence_parallel=True)
LAYOUTS = [
    *(
        pytest.param(
            backend, graphs, DENSE_TP2, id=f"{backend}-{'cuda_graphs' if graphs else 'eager'}"
        )
        for backend in ("triton", "flashinfer")
        for graphs in (False, True)
    ),
    # Without sequence parallelism every rank already holds all of the step's tokens.
    pytest.param("flashinfer", False, Layout(tp=2), id="flashinfer-eager-no_sp"),
    # MoE layers: TP = ETP = 2 with sequence parallelism, TP collectives on NVLS or NCCL.
    *(
        pytest.param(
            "flashinfer",
            True,
            Layout(tp=2, sequence_parallel=True, moe=True, etp=2, nvls=nvls),
            id=f"flashinfer-moe-tp2-etp2-sp-{'nvls' if nvls else 'nccl'}",
        )
        for nvls in (True, False)
    ),
    # EP = 2 over two data-parallel replicas, both serving, or the second idle.
    *(
        pytest.param(
            "flashinfer",
            True,
            Layout(moe=True, ep=2, dispatcher=dispatcher, idle_ep_rank=idle),
            id=f"flashinfer-moe-ep2-{'idle_rank' if idle else 'dp2'}-{dispatcher}",
        )
        for dispatcher in ("nvls", "nccl")
        for idle in (False, True)
    ),
    # MTP speculative decoding (draft, commit and verify forwards) in the same layouts.
    *(
        pytest.param(
            "flashinfer",
            True,
            Layout(tp=2, sequence_parallel=True, mtp=True, accept_drafts=accept),
            id=f"mtp-tp2-sp-{'accepted' if accept else 'rejected'}",
        )
        for accept in (False, True)
    ),
    pytest.param(
        "flashinfer",
        True,
        Layout(tp=2, sequence_parallel=True, moe=True, etp=2, mtp=True, accept_drafts=True),
        id="mtp-moe-tp2-etp2-sp-nvls-accepted",
    ),
    *(
        pytest.param(
            "flashinfer",
            True,
            Layout(
                moe=True,
                ep=2,
                dispatcher=dispatcher,
                idle_ep_rank=idle,
                mtp=True,
                accept_drafts=True,
            ),
            id=f"mtp-moe-ep2-{'idle_rank' if idle else 'dp2'}-{dispatcher}-accepted",
        )
        for dispatcher, idle in (("nvls", True), ("nccl", False))
    ),
]


@pytest.mark.parametrize("dsa_backend, cuda_graphs, layout", LAYOUTS)
def test_parallel_layout_matches_one_rank(tmp_path_dist_ckpt, dsa_backend, cuda_graphs, layout):
    """The model, saved at TP1 and loaded in a parallel layout, reproduces TP1's tokens and
    log-probs on the requests each rank serves."""
    _skip_without_backend(dsa_backend)
    if Utils.world_size % max(layout.tp, layout.ep):
        pytest.skip(f"{Utils.world_size} ranks do not split into the layout")
    prompts = _prompts()
    served = {}
    Utils.initialize_model_parallel(1, 1)  # The checkpoint directory syncs ranks.
    name = f"dsa_gqa_tp_{dsa_backend}_{cuda_graphs}_" + "_".join(map(str, astuple(layout)))
    with TempNamedDir(tmp_path_dist_ckpt / name) as checkpoint:
        reference = Layout(moe=layout.moe, mtp=layout.mtp, accept_drafts=layout.accept_drafts)
        for parallel in (reference, layout):
            Utils.initialize_model_parallel(
                parallel.tp,
                1,
                expert_model_parallel_size=parallel.ep,
                expert_tensor_parallel_size=parallel.etp,
            )
            model_parallel_cuda_manual_seed(
                123, inference_rng_tracker=True, use_cudagraphable_rng=False, force_reset_rng=True
            )
            torch.manual_seed(123)
            config = _config(parallel, cuda_graphs)
            model = _model(config)
            if parallel == layout:
                # One KV group, replicated on TP ranks; the indexer is duplicated on them.
                assert model.decoder.layers[0].self_attention.num_query_groups_per_partition == 1
                model.load_state_dict(
                    dist_checkpointing.load(model.sharded_state_dict(), checkpoint)
                )
            else:
                dist_checkpointing.save(model.sharded_state_dict(), checkpoint)
            served[parallel] = _serve(model, config, prompts, dsa_backend, cuda_graphs, parallel)
            del model
    Utils.destroy_model_parallel()
    _assert_matches(
        served[reference],
        served[layout],
        f"{layout} vs TP1",
        outlier_fraction=MOE_OUTLIERS if layout.moe else 0.0,
    )


@torch.inference_mode()
def _decode_host_syncs(model, config, layout: Layout):
    """Serve two greedy requests (an idle EP rank joins with dummy forwards) with every step under
    ``torch.cuda.set_sync_debug_mode("warn")``; returns the number of steady decode steps and the
    synchronization warnings raised in them."""
    context = DynamicInferenceContext(
        model_config=config,
        inference_config=InferenceConfig(
            max_sequence_length=2048,
            max_requests=8,
            max_tokens=2048,
            block_size_tokens=256,
            buffer_size_gb=0.2,
            unified_memory_level=0,
            num_cuda_graphs=4,
            cuda_graph_max_tokens=CUDA_GRAPH_MAX_TOKENS,
            use_flashinfer_fused_rope=False,
            dsa_backend="flashinfer",
            num_speculative_tokens=2,
        ),
    )
    controller = TextGenerationController(
        inference_wrapped_model=GPTInferenceWrapper(model, context),
        tokenizer=types.SimpleNamespace(
            vocab_size=VOCAB_SIZE, detokenize=lambda tokens, **kwargs: str(tokens[0])
        ),
    )
    if layout.accept_drafts:
        _favor_token_zero(controller)
    delete_cuda_graphs()
    engine = DynamicInferenceEngine(controller, context)
    generator = torch.Generator().manual_seed(11)
    # Short prompts (the prefill fits the graphs too), then a long greedy decode.
    if _owned(layout, 0):
        for request_id, length in enumerate((40, 90)):
            engine._add_request(
                DynamicInferenceRequest(
                    request_id=request_id,
                    prompt_tokens=torch.randint(VOCAB_SIZE, (length,), generator=generator),
                    sampling_params=SamplingParams(
                        num_tokens_to_generate=48, termination_id=-1, top_k=1
                    ),
                )
            )

    group = parallel_state.get_expert_model_parallel_group() if layout.ep > 1 else None
    violations, checked, step = [], 0, 0
    while True:
        work = torch.tensor([int(engine.has_unfinished_requests())], device="cuda")
        if group is not None:
            torch.distributed.all_reduce(work, op=torch.distributed.ReduceOp.MAX, group=group)
        if not work.item():
            break
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            torch.cuda.set_sync_debug_mode("warn")
            try:
                serving = engine.has_unfinished_requests()
                if serving:
                    finished = engine.step_modern()["finished_requests"]
                else:
                    controller.dummy_forward()  # Join the EP peer's step.
            finally:
                torch.cuda.set_sync_debug_mode("default")
        # A steady step: past the prefill and first decode, decode-only, graphed, and no
        # request finished. The serving rank decides; an idle rank mirrors its step.
        steady = torch.tensor(
            [
                int(
                    not serving
                    or (
                        step >= 3
                        and not finished
                        and context.using_cuda_graph_this_step()
                        and context.is_decode_only()
                    )
                )
            ],
            device="cuda",
        )
        if group is not None:
            torch.distributed.all_reduce(steady, op=torch.distributed.ReduceOp.MIN, group=group)
        if steady.item():
            checked += 1
            violations += [
                f"step {step}: {w.filename}:{w.lineno}: {w.message}"
                for w in caught
                if "synchroniz" in str(w.message)
            ]
        step += 1
    # Sync-debug mode does not see a D2H copy into pageable memory, which blocks the host until
    # the copy runs: the samples' CPU destinations must be pinned and contiguous (a strided
    # pinned view is staged through pageable memory).
    for n in (1, 2):
        views = controller._copy_async_sched_sample_to_cpu(
            torch.zeros(n, dtype=torch.int64, device="cuda"),
            controller._sampled_mtp_tokens_cuda[:, :n],
            controller._accepted_tokens_per_request[:n],
        )[:3]
        violations += [
            f"{n} rows: sample destination {i} is not a contiguous pinned tensor"
            for i, view in enumerate(views)
            if not (view.is_pinned() and view.is_contiguous())
        ]
    torch.cuda.synchronize()
    return checked, violations


SYNC_CHECK_LAYOUTS = [
    pytest.param(
        Layout(moe=True, ep=2, idle_ep_rank=True, mtp=True), False, id="ep2-idle-rejected"
    ),
    pytest.param(
        Layout(moe=True, ep=2, idle_ep_rank=True, mtp=True, accept_drafts=True),
        False,
        id="ep2-idle-accepted",
    ),
    pytest.param(
        Layout(moe=True, ep=2, idle_ep_rank=True, mtp=True, accept_drafts=True),
        True,
        id="ep2-idle-accepted-mxfp8",
    ),
    pytest.param(
        Layout(tp=2, sequence_parallel=True, moe=True, etp=2, mtp=True, accept_drafts=True),
        False,
        id="tp2-etp2-sp-accepted",
    ),
]


@pytest.mark.parametrize("layout, mxfp8", SYNC_CHECK_LAYOUTS)
def test_graphed_mtp_decode_steps_do_not_synchronize(layout, mxfp8):
    """Steady CUDA-graphed decode steps with MTP never block the host on the GPU.

    A blocking call inside a step (a scalar copied to the device through an index, a host list
    turned into a device tensor, a stream synchronize) stalls the host until all queued kernels
    finish, so it cannot prepare the next step while the GPU runs this one's MTP forwards. The
    serving rank and an idle EP rank (dummy forwards) run every step under
    ``torch.cuda.set_sync_debug_mode("warn")``; the steady steps (both prompts prefilled, decode
    only, CUDA-graphed, no request finishing) must raise no synchronization warning, and the
    samples' D2H copies must land in contiguous pinned memory. Event waits on queued copies
    (accepted counts, samples, bookkeeping H2D) are expected and not flagged.
    """
    _skip_without_backend("flashinfer")
    if Utils.world_size % max(layout.tp, layout.ep):
        pytest.skip(f"{Utils.world_size} ranks do not split into the layout")
    Utils.initialize_model_parallel(
        layout.tp, 1, expert_model_parallel_size=layout.ep, expert_tensor_parallel_size=layout.etp
    )
    model_parallel_cuda_manual_seed(
        123, inference_rng_tracker=True, use_cudagraphable_rng=False, force_reset_rng=True
    )
    torch.manual_seed(123)
    config = _config(layout, cuda_graphs=True, mxfp8=mxfp8)
    model = _model(config)
    if mxfp8:
        quantize_model_to_mxfp8(model, backend="triton")
    checked, violations = _decode_host_syncs(model, config, layout)
    del model
    _release_inference_buffers()
    Utils.destroy_model_parallel()
    assert checked >= 5, f"only {checked} steady decode steps were checked"
    assert not violations, "host synchronizations in graphed decode steps:\n" + "\n".join(
        violations
    )


@pytest.mark.parametrize("cuda_graphs", [False, True], ids=["eager", "cuda_graphs"])
def test_mxfp8_matches_bf16(monkeypatch, cuda_graphs):
    """With MXFP8 GEMMs (inference-optimized layers, fp8_recipe='mxfp8', MXFP8 parameters) the
    model serves within MXFP8's error of BF16 on the same weights. MXFP8 is checked to be in
    use: every attention, MLP and expert GEMM weight is MCore MXFP8 storage. Padding rows do not
    reach the live rows' quantization: an MXFP8 GEMM's live rows are bit-identical whatever its
    padding rows hold (MXFP8 scales each row's 32-element blocks; there is no tensor amax). The
    GEMMs that run are MCore's MXFP8 GEMMs; no Transformer Engine GEMM takes quantized operands."""
    _skip_without_backend("flashinfer")
    layout = Layout(moe=True)
    prompts = _prompts()
    Utils.initialize_model_parallel(1, 1)
    served = {}
    for mxfp8 in (False, True):
        model_parallel_cuda_manual_seed(
            123, inference_rng_tracker=True, use_cudagraphable_rng=False, force_reset_rng=True
        )
        torch.manual_seed(123)
        config = _config(layout, cuda_graphs, mxfp8=mxfp8)
        model = _model(config)
        if not mxfp8:
            weights = {
                name: value.clone()
                for name, value in model.state_dict().items()
                if not name.endswith("_extra_state")
            }
        else:
            missing, unexpected = model.load_state_dict(weights, strict=False)
            assert not unexpected and all(name.endswith("_extra_state") for name in missing)
            quantize_model_to_mxfp8(model, backend="triton")
            stored = [
                f"{name}.{attribute}"
                for name, module in model.named_modules()
                for attribute, value in vars(module).items()
                if isinstance(value, MXFP8Tensor)
            ]
            print(f"MXFP8 weights ({len(stored)}): {stored}")
            for gemm in ("linear_qkv", "linear_proj", "mlp.linear_fc1", "mlp.linear_fc2"):
                for layer in (0, 2) if gemm.startswith("linear") else (3,):
                    assert any(f"layers.{layer}." in w and gemm in w for w in stored), (gemm, layer)
            assert any("layers.1.mlp.experts" in w for w in stored), "experts are not MXFP8"

            linear = model.decoder.layers[0].self_attention.linear_qkv
            live = torch.randn(16, 1, linear.weight.shape[-1], device="cuda", dtype=torch.bfloat16)
            outputs = []
            for padding in (0.0, 1e4, float("nan")):
                rows = torch.full((64, 1, live.size(-1)), padding, device="cuda", dtype=live.dtype)
                rows[:16] = live
                outputs.append(linear(rows)[0][:16])
            assert torch.isfinite(outputs[0]).all()
            assert all(torch.equal(output, outputs[0]) for output in outputs[1:])
        if mxfp8:
            gemms = _count_gemms(monkeypatch)
        served[mxfp8] = _serve(model, config, prompts, "flashinfer", cuda_graphs, layout)
        del model
    Utils.destroy_model_parallel()
    print(f"MXFP8 GEMM calls: {gemms}")
    assert gemms["mcore_mxfp8"] > 0 and gemms["mcore_mxfp8_experts"] > 0
    assert gemms["te_quantized"] == 0
    _assert_matches(
        served[False],
        served[True],
        "MXFP8 vs BF16",
        mean_budget=5e-2,
        max_budget=0.5,
        outlier_fraction=MOE_OUTLIERS,
    )


def _count_gemms(monkeypatch):
    """Count the MCore MXFP8 GEMMs of inference-optimized linears and experts, and the Transformer
    Engine GEMMs that take a quantized operand."""
    from transformer_engine.pytorch.module import layernorm_linear as te_layernorm_linear
    from transformer_engine.pytorch.module import linear as te_linear
    from transformer_engine.pytorch.tensor import QuantizedTensorStorage

    calls = {"mcore_mxfp8": 0, "mcore_mxfp8_experts": 0, "te_quantized": 0}

    def count(module, name, key, quantized_only=False):
        original = getattr(module, name)

        def counted(*args, **kwargs):
            operands = [a for arg in args[:2] for a in (arg if isinstance(arg, list) else [arg])]
            if not quantized_only or any(isinstance(a, QuantizedTensorStorage) for a in operands):
                calls[key] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(module, name, counted)

    count(inference_layers, "mm_mxfp8", "mcore_mxfp8")
    count(fused_moe, "_mxfp8_grouped_mm", "mcore_mxfp8_experts")
    for module in (te_linear, te_layernorm_linear):
        assert hasattr(module, "general_gemm"), module.__name__
        count(module, "general_gemm", "te_quantized", quantized_only=True)
    return calls


@pytest.mark.parametrize(
    "backend, sparse_loss, dense_warmup",
    [
        pytest.param("min-memory-triton", True, False, id="min_mem_triton_sparse"),
        pytest.param("min-memory-triton", False, False, id="min_mem_triton_dense_loss"),
        pytest.param("min-memory-triton", False, True, id="min_mem_triton_dense_warmup"),
        pytest.param("min-memory-torch", True, False, id="min_mem_torch_sparse"),
        pytest.param("reference", True, False, id="reference_sparse"),
    ],
)
def test_training_sequence_parallel_matches_non_sp(backend, sparse_loss, dense_warmup):
    """TP2 + SP matches TP2 non-SP logits and parameter gradients across all DSA-GQA backends."""
    Utils.initialize_model_parallel(2, 1)
    try:
        model_parallel_cuda_manual_seed(123)
        torch.manual_seed(123)
        seq_len, batch_size, topk = 64, 2, 32
        cfg_kwargs = dict(
            cuda_graphs=False,
            dsa_kernel_backend=backend,
            dsa_indexer_use_sparse_loss=sparse_loss,
            dsa_fwd_use_dense_attn=dense_warmup,
            topk=topk,
        )
        baseline = _model(_config(Layout(tp=2, sequence_parallel=False), **cfg_kwargs))
        sp_model = _model(_config(DENSE_TP2, **cfg_kwargs))

        # Sync weights across DP peers (so every TP replica shares the same weights) and copy
        # baseline weights into the SP model.
        dp_group = parallel_state.get_data_parallel_group()
        dp_src = torch.distributed.get_process_group_ranks(dp_group)[0]
        tp_group = parallel_state.get_tensor_model_parallel_group()
        tp_src = torch.distributed.get_process_group_ranks(tp_group)[0]
        for param in baseline.parameters():
            if getattr(param, "tensor_model_parallel", False):
                torch.distributed.broadcast(param.data, src=dp_src, group=dp_group)
            else:
                torch.distributed.broadcast(param.data, src=tp_src, group=tp_group)
                torch.distributed.broadcast(param.data, src=dp_src, group=dp_group)
        sp_model.load_state_dict(baseline.state_dict())

        gen = torch.Generator(device="cuda").manual_seed(77)
        tokens = torch.randint(VOCAB_SIZE, (batch_size, seq_len), device="cuda", generator=gen)
        positions = torch.arange(seq_len, device="cuda").unsqueeze(0).expand(batch_size, -1)
        loss_weights = torch.randn(
            batch_size, seq_len, VOCAB_SIZE // 2, device="cuda", generator=gen
        )

        # Eval (no-grad) forward parity.
        baseline.eval()
        sp_model.eval()
        with torch.no_grad():
            eval_ref = baseline(input_ids=tokens, position_ids=positions, attention_mask=None)
            eval_sp = sp_model(input_ids=tokens, position_ids=positions, attention_mask=None)
        torch.testing.assert_close(eval_sp.float(), eval_ref.float(), rtol=1e-2, atol=1e-2)

        # Training forward + backward parity.
        baseline.train()
        sp_model.train()
        ref_logits = baseline(input_ids=tokens, position_ids=positions, attention_mask=None)
        sp_logits = sp_model(input_ids=tokens, position_ids=positions, attention_mask=None)
        torch.testing.assert_close(sp_logits.float(), ref_logits.float(), rtol=1e-2, atol=1e-2)

        (ref_logits.float() * loss_weights).sum().backward()
        (sp_logits.float() * loss_weights).sum().backward()

        for (name, ref_p), (sp_name, sp_p) in zip(
            baseline.named_parameters(), sp_model.named_parameters()
        ):
            assert name == sp_name
            assert (ref_p.grad is None) == (sp_p.grad is None), name
            if ref_p.grad is None:
                continue
            sp_grad = sp_p.grad.float().clone()
            if getattr(sp_p, "average_gradients_across_tp_domain", False):
                torch.distributed.all_reduce(
                    sp_grad, op=torch.distributed.ReduceOp.AVG, group=tp_group
                )
            elif getattr(sp_p, "sequence_parallel", False):
                torch.distributed.all_reduce(sp_grad, group=tp_group)
            ref_grad = ref_p.grad.float()
            rel_err = (sp_grad - ref_grad).norm() / ref_grad.norm().clamp_min(1e-12)
            assert (
                torch.isfinite(sp_grad).all() and rel_err < 3e-2
            ), f"{backend} {name}: rel_err={rel_err.item():.3e}"
            # Duplicated indexer weights must not be SP-summed and must match across TP ranks.
            if ".indexer.linear_" in name:
                assert not getattr(sp_p, "sequence_parallel", False)
                peer_grad = sp_grad.clone()
                torch.distributed.broadcast(peer_grad, src=tp_src, group=tp_group)
                torch.testing.assert_close(sp_grad, peer_grad, rtol=1e-3, atol=1e-3)
    finally:
        Utils.destroy_model_parallel()


def test_training_tp_sp_matches_tp1(tmp_path_dist_ckpt):
    """TP2 + SP training logits and duplicated indexer gradients match TP1."""
    Utils.initialize_model_parallel(1, 1)
    seq_len, batch_size, topk = 64, 2, 32
    gen = torch.Generator(device="cuda").manual_seed(99)
    tokens = torch.randint(VOCAB_SIZE, (batch_size, seq_len), device="cuda", generator=gen)
    positions = torch.arange(seq_len, device="cuda").unsqueeze(0).expand(batch_size, -1)
    loss_weights = torch.randn(batch_size, seq_len, VOCAB_SIZE, device="cuda", generator=gen)

    results = {}
    with TempNamedDir(tmp_path_dist_ckpt / "dsa_gqa_train_tp_sp") as checkpoint:
        for tp in (1, 2):
            Utils.initialize_model_parallel(tp, 1)
            model_parallel_cuda_manual_seed(123)
            torch.manual_seed(123)
            cfg = _config(
                Layout(tp=tp, sequence_parallel=tp > 1),
                cuda_graphs=False,
                dsa_kernel_backend="min-memory-triton",
                dsa_indexer_use_sparse_loss=True,
                topk=topk,
            )
            model = _model(cfg).train()
            if tp == 1:
                dist_checkpointing.save(model.sharded_state_dict(), checkpoint)
            else:
                assert model.decoder.layers[0].self_attention.num_query_groups_per_partition == 1
                model.load_state_dict(
                    dist_checkpointing.load(model.sharded_state_dict(), checkpoint)
                )
            logits = model(
                input_ids=tokens,
                position_ids=positions,
                attention_mask=None,
                runtime_gather_output=True,
            )
            (logits.float() * loss_weights).sum().backward()
            indexer_grads = {
                name: p.grad.float().clone()
                for name, p in model.named_parameters()
                if ".indexer.linear_" in name and p.grad is not None
            }
            results[tp] = (logits.detach().float().clone(), indexer_grads)
            Utils.destroy_model_parallel()

    ref_logits, ref_grads = results[1]
    sp_logits, sp_grads = results[2]
    logit_delta = (sp_logits.log_softmax(-1) - ref_logits.log_softmax(-1)).abs()
    assert logit_delta.mean() < 1e-2 and logit_delta.max() < 0.1
    assert sp_grads.keys() == ref_grads.keys() and sp_grads
    for name in ref_grads:
        rel_err = (sp_grads[name] - ref_grads[name]).norm() / ref_grads[name].norm().clamp_min(
            1e-12
        )
        assert rel_err < 3e-2, f"{name}: TP2+SP vs TP1 rel_err={rel_err.item():.3e}"
