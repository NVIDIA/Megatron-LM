# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""GTP weight-remat correctness with Multi-Token Prediction (MTP).

GTP's chain assumes one consume per weight per pass: one all-gather from its neighbour, one
backward in reverse chain order. MTP consumes the shared embedding/output_layer once per
prediction head, and under ``mtp_use_repeated_layer`` replays its own layer once per depth.

Three ways that breaks:

  * Forward -- consumes past the first get no all-gather of their own, so the GEMM reads
    whatever the shared buffer last held.
  * Backward -- a weight's reduce-scatters overlap. They share one ticket and one tracked
    handle, so a later one overwrites an earlier result and drops a head's gradient.
  * Backward -- a shared weight is reached far from its chain position, so the deferred
    finalize cannot assume its successor has a reduce-scatter pending (``KeyError: None``).

Only the third ever raised. The other two just train on wrong numbers, hence the numeric and
accounting guards below rather than smoke tests.
"""

import pytest
import torch
import torch.distributed as dist

from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.gtp_api import HAVE_GTP

if not HAVE_GTP:
    pytest.skip("GTP requires TransformerEngine >= 2.19", allow_module_level=True)

from megatron.core.tensor_parallel.generalized_tensor_parallelism import GTPShardedParam
from tests.unit_tests.generalized_tensor_parallel.gtp_test_utils import (  # noqa: F401
    _run_distributed,
    _torchrun_dist_init,
    reset_fp8_state,
    reset_gtp_globals,
)

HIDDEN = 128
NUM_HEADS = 8
FFN_HIDDEN = 256
NUM_LAYERS = 2
MTP_NUM_LAYERS = 2
VOCAB = 128
SEQ = 16
BATCH = 2
NUM_EXPERTS = 4
dtype = torch.bfloat16


def _expert_parallel_kwargs(moe, world_size):
    """MoE runs EP x EGTP over the world (mirrors the a55b shape: EP2 x EGTP2 on 4 ranks)."""
    if not moe:
        return {}
    return dict(expert_model_parallel_size=2, expert_gtp_remat_size=world_size // 2)


def _build_mtp_gpt_model(
    repeated_layer=False,
    moe=False,
    early_backward=False,
    kv_channels=HIDDEN // NUM_HEADS,
    ffn_hidden_size=FFN_HIDDEN,
):
    """Full GPTModel (embedding + decoder + output_layer) with an MTP block attached.

    ``moe=True`` puts grouped experts in both the decoder and the MTP layer, which is what puts
    weights on the ``GTP_remat_grouped_fc1/fc2`` chains -- a separate code path from the dense
    chain, with its own one-block-ahead prefetch and double buffering.
    """
    from megatron.core.models.gpt import GPTModel
    from megatron.core.models.gpt.gpt_layer_specs import (
        get_gpt_layer_with_transformer_engine_spec,
        get_gpt_mtp_block_spec,
    )
    from megatron.core.transformer.enums import AttnBackend
    from megatron.core.transformer.transformer_config import TransformerConfig

    moe_kwargs = (
        dict(
            num_moe_experts=NUM_EXPERTS,
            moe_router_topk=2,
            moe_ffn_hidden_size=FFN_HIDDEN,
            moe_grouped_gemm=True,
            moe_token_dispatcher_type="alltoall",
            moe_aux_loss_coeff=0.0,
        )
        if moe
        else {}
    )
    config = TransformerConfig(
        num_layers=NUM_LAYERS,
        hidden_size=HIDDEN,
        num_attention_heads=NUM_HEADS,
        kv_channels=kv_channels,
        ffn_hidden_size=ffn_hidden_size,
        use_cpu_initialization=False,
        params_dtype=dtype,
        bf16=True,
        add_bias_linear=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        # The unit-test conftest pins NVTE_FLASH_ATTN=0 / NVTE_FUSED_ATTN=0; AttnBackend.auto
        # asserts they are unset or 1, so select the backend that matches that env.
        attention_backend=AttnBackend.unfused,
        mtp_num_layers=MTP_NUM_LAYERS,
        mtp_use_repeated_layer=repeated_layer,
        mtp_loss_early_backward=early_backward,
        mtp_loss_scaling_factor=0.1,
        **moe_kwargs,
    )
    spec = get_gpt_layer_with_transformer_engine_spec(
        num_experts=NUM_EXPERTS if moe else None, moe_grouped_gemm=moe
    )
    return GPTModel(
        config=config,
        transformer_layer_spec=spec,
        vocab_size=VOCAB,
        max_sequence_length=SEQ,
        pre_process=True,
        post_process=True,
        mtp_block_spec=get_gpt_mtp_block_spec(config, spec, use_transformer_engine=True),
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
    ).cuda()


def _forward_backward(model, main_grad_dtype=torch.float32, microbatches=1):
    """``microbatches`` fwd+bwd on fixed batches, then drain GTP comms the way production does.

    ``main_grad_dtype`` picks the wgrad branch: fp32 against bf16 activations widens the GEMM
    epilogue, bf16 makes the dtypes match and selects the zero-copy write into the reduce-scatter
    send buffer. Production spells these --accumulate-allreduce-grads-in-fp32 and
    --grad-reduce-in-bf16 respectively.

    main_grad is zeroed ONCE and the drain runs ONCE after the loop, mirroring
    finalize_model_grads_func being called outside the microbatch loop in
    pipeline_parallel/schedules.py. That is what makes an accumulation window span the whole
    iteration rather than a single microbatch.
    """
    from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
        finalize_gtp_forward_counts,
        wait_for_gtp_grad_reduction_on_current_stream,
    )

    for p in model.parameters():
        p.main_grad = torch.zeros(p.shape, dtype=main_grad_dtype, device='cuda')

    gen = torch.Generator(device='cuda').manual_seed(7)
    position_ids = torch.arange(SEQ, device='cuda').unsqueeze(0).expand(BATCH, SEQ)
    losses = []
    for microbatch in range(microbatches):
        # Fresh data per microbatch: identical batches would hide an ordering bug.
        input_ids = torch.randint(0, VOCAB, (BATCH, SEQ), device='cuda', generator=gen)
        labels = torch.randint(0, VOCAB, (BATCH, SEQ), device='cuda', generator=gen)
        # TE rejects fp32 activations against bf16 params outside an autocast region.
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            loss = model(input_ids, position_ids, attention_mask=None, labels=labels).mean()
        if microbatch == microbatches - 1:
            finalize_gtp_forward_counts(model)
        loss.backward()
        losses.append(float(loss.item()))
    # The production fence. Without it an accumulated wgrad never flushes and main_grad stays 0.
    wait_for_gtp_grad_reduction_on_current_stream()
    torch.cuda.synchronize()
    return sum(losses) / len(losses)


def _gathered_main_grads(model):
    """Full (unsharded) main_grad per param name; GTP shards all-gathered over their own axis.

    Expert weights shard over expert_gtp_remat, dense weights over gtp_remat.
    """
    from megatron.core import parallel_state as ps

    out = {}
    for name, p in model.named_parameters():
        mg = p.main_grad
        if isinstance(p, GTPShardedParam):
            group = (
                ps.get_expert_gtp_weight_remat_group()
                if ('experts' in name or not getattr(p, 'allreduce', True))
                else ps.get_gtp_weight_remat_group()
            )
            shards = [torch.empty_like(mg) for _ in range(group.size())]
            dist.all_gather(shards, mg.contiguous(), group=group)
            out[name] = torch.cat(shards, dim=0).float().cpu()
        else:
            out[name] = mg.detach().float().cpu()
    return out


def _assert_grouped_chains_used(model, moe):
    """With MoE the MTP layer's experts must land on the grouped fc1/fc2 chains.

    Those chains use one-block-ahead prefetch with a shape-keyed double buffer, which is a
    different hazard from the dense chain -- so a MoE-flavoured run that quietly produced no
    grouped-chain params would be testing nothing new.
    """
    from megatron.core.tensor_parallel.generalized_tensor_parallelism import _chain_is_grouped

    grouped_mtp = [
        n
        for n, p in model.named_parameters()
        if isinstance(p, GTPShardedParam)
        and 'mtp.' in n
        and _chain_is_grouped(getattr(p, 'chain_id', ''))
    ]
    if moe:
        assert grouped_mtp, "MoE variant produced no MTP params on a grouped fc1/fc2 chain"
    else:
        assert not grouped_mtp, f"dense variant unexpectedly used grouped chains: {grouped_mtp}"


def _assert_eh_proj_shares_rs_key_with_attention_proj(model):
    """The MTP eh_proj and attention output projection draw RS outputs from one cache key, so
    the shapes test keeps exercising the buffer collision it guards against."""
    from megatron.core.tensor_parallel.generalized_tensor_parallelism import get_global_GTP_cache

    params = dict(model.named_parameters())
    eh_proj = [p for n, p in params.items() if n.startswith("mtp.") and "eh_proj" in n]
    proj = [
        p for n, p in params.items() if n.startswith("mtp.") and "self_attention.linear_proj" in n
    ]
    assert len(eh_proj) == 1 and len(proj) == 1, (sorted(params), eh_proj, proj)
    slots = get_global_GTP_cache()._slots
    keys = [slots[p._rs_ticket].key for p in (eh_proj[0], proj[0])]
    assert keys[0] == keys[1], f"eh_proj and linear_proj RS cache keys differ: {keys}"


def _worker_shared_weight_grads(
    rank,
    world_size,
    port,
    repeated_layer=False,
    moe=False,
    early_backward=False,
    microbatches=1,
    shapes=None,
):
    """Overlapped GTP must produce the same loss and gradients as all-synchronous GTP, with MTP.

    Both phases run the SAME model, sharding (gtp_remat=world), init weights and batches -- only
    ``GTP_CONFIG.weight_prefetch`` and ``GTP_CONFIG.async_reduction`` differ. The synchronous
    phase gathers on demand and reduce-scatters and accumulates inline on every wgrad, so it has
    no prefetch, buffer reuse, deferred drain or repeated-backward hazard; it is a trusted
    reference for exactly the code the overlapped path adds. Each phase runs three iterations and
    compares the last: the second records every chain's consumes and its fence builds the
    prefetch plans, so the third runs planned. Holding the sharding identical on both sides also
    keeps every DP/GTP grad-scaling subtlety out of the comparison.

    The planned iteration must also leave no on-demand all-gather but the embedding's, whose
    shard is only final right before the iteration.
    """
    from megatron.core import parallel_state as ps
    from megatron.core.tensor_parallel.generalized_tensor_parallelism import GTP_CONFIG
    from megatron.core.tensor_parallel.gtp_api import classify_gtp_remat_chains
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

    P = GTPShardedParam
    o_ondemand = P._all_gather_weight_on_demand
    on_demand = set()

    def ondemand(self, fwd, recompute=False, recompute_prev=None):
        if not recompute:
            on_demand.add(f"{self._debug_name}.{'fwd' if fwd else 'bwd'}")
        return o_ondemand(self, fwd, recompute, recompute_prev)

    saved = (GTP_CONFIG.pad_for_alignment, GTP_CONFIG.weight_prefetch, GTP_CONFIG.async_reduction)
    grads, losses = {}, {}
    try:
        # pad_for_alignment=0 keeps each shard exactly 1/gtp of the full weight, so the
        # all-gather in _gathered_main_grads reconstructs the unsharded gradient directly.
        GTP_CONFIG.pad_for_alignment = 0
        P._all_gather_weight_on_demand = ondemand
        for phase, overlap in (("sync_ref", False), ("overlap", True)):
            GTP_CONFIG.weight_prefetch = GTP_CONFIG.async_reduction = overlap
            ps.destroy_model_parallel()
            ps.initialize_model_parallel(
                tensor_model_parallel_size=1,
                pipeline_model_parallel_size=1,
                gtp_remat_size=world_size,
                **_expert_parallel_kwargs(moe, world_size),
            )
            model_parallel_cuda_manual_seed(42)
            torch.manual_seed(42)

            model = _build_mtp_gpt_model(repeated_layer, moe, early_backward, **(shapes or {}))
            classify_gtp_remat_chains([model])
            shared = [
                n
                for n, p in model.named_parameters()
                if isinstance(p, GTPShardedParam)
                and ("output_layer" in n or "word_embeddings" in n)
            ]
            assert len(shared) == 2, (
                f"expected embedding + output_layer to be GTP-sharded (the MTP-shared weights), "
                f"got {shared} -- test would not exercise the shared-weight path"
            )
            _assert_grouped_chains_used(model, moe)

            for _ in range(2):
                _forward_backward(model, microbatches=microbatches)
            on_demand.clear()
            losses[phase] = _forward_backward(model, microbatches=microbatches)
            grads[phase] = _gathered_main_grads(model)
            if shapes is not None and overlap:
                _assert_eh_proj_shares_rs_key_with_attention_proj(model)

            del model
            ps.destroy_model_parallel()
            GTPShardedParam._chain_state.clear()
            GTPShardedParam._recompute_chain_state.clear()
            GTPShardedParam._link_tables_flushed = False
    finally:
        P._all_gather_weight_on_demand = o_ondemand
        GTP_CONFIG.pad_for_alignment, GTP_CONFIG.weight_prefetch, GTP_CONFIG.async_reduction = saved

    ref, test = grads["sync_ref"], grads["overlap"]
    assert set(ref) == set(test), "param sets differ between phases"
    assert losses["overlap"] == losses["sync_ref"], losses
    differ = [n for n in ref if not torch.equal(ref[n], test[n])]
    assert not differ, (
        f"gradients differ between overlapped and synchronous GTP: {differ}. A weight consumed "
        f"more than once per forward had a gather read stale, or one of its wgrad "
        f"reduce-scatters dropped or overwritten."
    )
    # The cold start fires once per iteration: a later microbatch's first expert gather per list
    # finds its buffer busy until the previous use on that list, so it is gathered on demand.
    later_microbatch = {
        n for n in on_demand if microbatches > 1 and "decoder.layers.0.mlp.experts" in n
    }
    assert on_demand - later_microbatch == {"embedding.word_embeddings.weight.fwd"}, sorted(
        on_demand
    )


def _worker_wgrad_accum_matches_per_backward_rs(
    rank,
    world_size,
    port,
    repeated_layer=False,
    moe=False,
    symm=False,
    microbatches=1,
    iterations=1,
):
    """Summing a weight's repeated backwards before ONE reduce-scatter must not change grads.

    output_layer and the embedding take one backward per MTP depth plus one for the main model.
    Without accumulation each issues its own reduce-scatter and adds the resulting shard into
    main_grad. With accumulation on, output_layer's GEMM epilogue and the embedding's lookup
    backward sum them in the wgrad buffer instead, and a single RS runs once the window closes.
    Same total, different order of summation, so the reduced gradients must agree -- and both
    RS counts must actually drop, or the test is passing on a feature that never ran.

    ``symm=True`` covers the OTHER wgrad path. Which branch of the backward computes the wgrad is
    chosen by dtype: fp32 main_grad against bf16 activations widens the GEMM epilogue, while a
    main_grad matching the activation dtype writes straight into the registered reduce-scatter
    send buffer (use_zero_copy_wgrad). Both consume the accumulate flag, and only the first is
    reachable with this file's default fp32 main_grad -- so without this variant the zero-copy
    path, which is what --grad-reduce-in-bf16 plus --gtp-remat-nccl-ub actually runs, would have
    no coverage at all. The path taken is asserted below, not assumed.
    """
    from megatron.core import parallel_state as ps
    from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
        GTP_CONFIG,
        wait_for_gtp_grad_reduction_on_current_stream,
    )
    from megatron.core.tensor_parallel.gtp_api import classify_gtp_remat_chains
    from megatron.core.tensor_parallel.gtp_symmetric_memory import (
        deregister_and_clear_gtp_symm_pools,
        register_gtp_symm_pool,
    )
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

    saved_pad = GTP_CONFIG.pad_for_alignment
    orig_rs = GTPShardedParam._reduce_scatter
    grads, losses, rs_counts = {}, {}, {}
    zero_copy_seen = {}
    try:
        GTP_CONFIG.pad_for_alignment = 0
        for phase, accum in (("per_backward_rs", False), ("accumulated", True)):
            counts = {}

            def _counting_rs(self, wgrads, *a, _counts=counts, **kw):
                _counts[self._debug_name] = _counts.get(self._debug_name, 0) + 1
                return orig_rs(self, wgrads, *a, **kw)

            GTPShardedParam._reduce_scatter = _counting_rs

            ps.destroy_model_parallel()
            ps.initialize_model_parallel(
                tensor_model_parallel_size=1,
                pipeline_model_parallel_size=1,
                gtp_remat_size=world_size,
                **_expert_parallel_kwargs(moe, world_size),
            )
            model_parallel_cuda_manual_seed(42)
            torch.manual_seed(42)
            if symm:
                # use_zero_copy_wgrad needs the symmetric pool (--gtp-remat-nccl-ub).
                register_gtp_symm_pool(ps.get_gtp_weight_remat_group())

            model = _build_mtp_gpt_model(repeated_layer, moe)
            classify_gtp_remat_chains([model])
            # _wgrad_accum_enabled is the only switch; clear it for the baseline phase.
            if not accum:
                for p in model.parameters():
                    if isinstance(p, GTPShardedParam):
                        p._wgrad_accum_enabled = False
            # Exercise fresh forward counts across multiple accumulation windows.
            for _ in range(iterations - 1):
                _forward_backward(
                    model,
                    main_grad_dtype=torch.bfloat16 if symm else torch.float32,
                    microbatches=microbatches,
                )
            counts.clear()
            losses[phase] = _forward_backward(
                model,
                main_grad_dtype=torch.bfloat16 if symm else torch.float32,
                microbatches=microbatches,
            )
            zero_copy_seen[phase] = {
                n: p.use_zero_copy_wgrad(torch.bfloat16)
                for n, p in model.named_parameters()
                if n.endswith("output_layer.weight") and hasattr(p, "use_zero_copy_wgrad")
            }
            wait_for_gtp_grad_reduction_on_current_stream()
            grads[phase] = _gathered_main_grads(model)
            rs_counts[phase] = dict(counts)

            del model
            ps.destroy_model_parallel()
            if symm:
                # The pool outlives the process group; the next phase reuses the name.
                deregister_and_clear_gtp_symm_pools()
            GTPShardedParam._chain_state = {}
            GTPShardedParam._recompute_chain_state = {}
            GTPShardedParam._link_tables_flushed = False
    finally:
        GTPShardedParam._reduce_scatter = orig_rs
        GTP_CONFIG.pad_for_alignment = saved_pad
        if symm:
            deregister_and_clear_gtp_symm_pools()

    if rank != 0:
        return

    ref_counts, acc_counts = rs_counts["per_backward_rs"], rs_counts["accumulated"]
    ol = [n for n in ref_counts if n.endswith("output_layer.weight")]
    assert len(ol) == 1, f"expected one output_layer weight, got {ol}"
    name = ol[0]
    emb = "embedding.word_embeddings.weight"
    # The embedding is the chain head: it reduce-scatters at its last use, so the count still
    # has to collapse to one per iteration.
    assert ref_counts.get(emb, 0) > 1 and acc_counts.get(emb, 0) == 1, (
        f"embedding reduce-scatters {ref_counts.get(emb, 0)} -> {acc_counts.get(emb, 0)}, "
        "expected several -> 1"
    )

    # The wgrad path is selected by dtype + pool registration, so assert the intended branch was
    # reached -- otherwise the variant silently re-tests the default one.
    for phase, seen in zero_copy_seen.items():
        assert seen, f"{phase}: no output_layer GTPShardedParam found to check the wgrad path"
        assert all(v is symm for v in seen.values()), (
            f"{phase}: expected use_zero_copy_wgrad=={symm} for output_layer, got {seen}. "
            f"symm={symm} must select the {'zero-copy' if symm else 'epilogue-widening'} "
            "wgrad branch, or this variant covers the wrong code path."
        )
    assert ref_counts[name] > 1, (
        f"baseline issued only {ref_counts[name]} reduce-scatter(s) for {name}; MTP should give "
        "it several backwards, so there is nothing to collapse and the test is vacuous"
    )
    # One RS for the whole iteration, across ALL microbatches.
    assert acc_counts.get(name, 0) == 1, (
        f"accumulated phase issued {acc_counts.get(name, 0)} reduce-scatters for {name}, "
        f"expected exactly 1 (baseline had {ref_counts[name]})"
    )
    assert ref_counts[name] >= microbatches, (
        f"baseline issued {ref_counts[name]} reduce-scatters for {name} across {microbatches} "
        "microbatches; expected at least one per microbatch, so the loop is not running"
    )

    ref, test = grads["per_backward_rs"], grads["accumulated"]
    assert set(ref) == set(test), "param sets differ between phases"
    torch.testing.assert_close(
        torch.tensor(losses["accumulated"]),
        torch.tensor(losses["per_backward_rs"]),
        atol=1e-2,
        rtol=1e-2,
    )
    max_err, worst = 0.0, None
    for n, g in ref.items():
        denom = g.abs().max().item()
        if denom < 1e-30:
            continue
        rel = (g - test[n]).abs().max().item() / denom
        if rel > max_err:
            max_err, worst = rel, n
    print(
        f"[wgrad-accum repeated={repeated_layer} moe={moe}] "
        f"RS {ref_counts[name]} -> {acc_counts[name]} for output_layer, "
        f"{ref_counts[emb]} -> {acc_counts[emb]} for the embedding; "
        f"max rel grad diff={max_err:.3e} ({worst})",
        flush=True,
    )
    # Tolerance, not equality: summation order differs. A dropped contribution lands near 1.0.
    assert (
        max_err < 2e-2
    ), f"wgrad accumulation changed gradients (max rel {max_err:.3e} on {worst})"


def _worker_runs_end_to_end(rank, world_size, port, repeated_layer=False, moe=False):
    """GTP + MTP completes a fwd+bwd at all (regression guard for the KeyError: None crash)."""
    from megatron.core import parallel_state as ps
    from megatron.core.tensor_parallel.generalized_tensor_parallelism import GTP_CONFIG
    from megatron.core.tensor_parallel.gtp_api import classify_gtp_remat_chains
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

    saved_pad = GTP_CONFIG.pad_for_alignment
    try:
        GTP_CONFIG.pad_for_alignment = 0
        ps.destroy_model_parallel()
        ps.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            gtp_remat_size=world_size,
            **_expert_parallel_kwargs(moe, world_size),
        )
        model_parallel_cuda_manual_seed(42)
        torch.manual_seed(42)

        model = _build_mtp_gpt_model(repeated_layer, moe)
        classify_gtp_remat_chains([model])
        mtp_gtp = [
            n
            for n, p in model.named_parameters()
            if isinstance(p, GTPShardedParam) and ".mtp." in f".{n}"
        ]
        assert mtp_gtp, "no MTP parameter was GTP-sharded; test would be vacuous"
        _assert_grouped_chains_used(model, moe)

        loss = _forward_backward(model)
        assert torch.isfinite(torch.tensor(loss)), f"non-finite loss {loss}"
        for name, p in model.named_parameters():
            assert torch.isfinite(p.main_grad).all(), f"non-finite grad in {name}"

        del model
        ps.destroy_model_parallel()
        GTPShardedParam._chain_state.clear()
        GTPShardedParam._recompute_chain_state.clear()
        GTPShardedParam._link_tables_flushed = False
    finally:
        GTP_CONFIG.pad_for_alignment = saved_pad


def _worker_repeated_consume_reads_current_weight(
    rank, world_size, port, repeated_layer=False, moe=False
):
    """Every consume reads its weight's current gather, however often it is consumed per pass.

    MTP consumes the shared weights once per prediction head and replays the MTP block once per
    depth, while the chain neighbours run once. A consume that read whatever the shared buffer
    last held would keep the loss finite and merely wrong -- silently. So every consume served
    without a gather of its own (a prefetch, or a gather still resident in its buffer) is
    compared with a fresh all-gather of the weight's current shard, over the default-plan, the
    recording and the first planned iteration, with the shards changed in between like a step.

    Does not cover the recompute chain (separate ``_recompute_*`` slots).
    """
    from collections import defaultdict

    from megatron.core import parallel_state as ps
    from megatron.core.tensor_parallel.generalized_tensor_parallelism import GTP_CONFIG
    from megatron.core.tensor_parallel.gtp_api import classify_gtp_remat_chains
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

    P = GTPShardedParam
    o_get = P._get_prefetched_weight
    served, violations = defaultdict(int), []

    def get_prefetched(self, fwd):
        out = o_get(self, fwd)
        for w, got in zip(self._weights, out if self.is_routed_expert else [out]):
            shard = w.get_padded_shard().detach().contiguous()
            full = shard.new_empty((shard.shape[0] * w.group.size(), *shard.shape[1:]))
            dist.all_gather_into_tensor(full, shard, group=w.group)
            if not torch.equal(got, full[: got.shape[0]]):
                violations.append(f"{w._debug_name} ({'fwd' if fwd else 'bwd'})")
        served[(self._debug_name, bool(fwd))] += 1
        return out

    saved_pad = GTP_CONFIG.pad_for_alignment
    try:
        GTP_CONFIG.pad_for_alignment = 0
        P._get_prefetched_weight = get_prefetched

        ps.destroy_model_parallel()
        ps.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            gtp_remat_size=world_size,
            **_expert_parallel_kwargs(moe, world_size),
        )
        model_parallel_cuda_manual_seed(42)
        torch.manual_seed(42)

        model = _build_mtp_gpt_model(repeated_layer, moe)
        classify_gtp_remat_chains([model])
        for _ in range(3):
            _forward_backward(model)  # ends at the fence, like finalize_model_grads
            with torch.no_grad():
                for p in model.parameters():
                    p.add_(0.01)  # the optimizer step
        del model
    finally:
        # _run_distributed shares ONE process across tests: undo everything even on failure.
        P._get_prefetched_weight = o_get
        GTP_CONFIG.pad_for_alignment = saved_pad
        ps.destroy_model_parallel()
        GTPShardedParam._chain_state.clear()
        GTPShardedParam._recompute_chain_state.clear()
        GTPShardedParam._link_tables_flushed = False

    # Every rank asserts: the checks are rank-local, so rank 0 alone could miss a violation.
    assert any(n > 1 for n in served.values()), (
        "no GTP weight was served more than once without its own gather, so this test would "
        "pass even with stale reads -- check that MTP is still attached and GTP-sharded"
    )
    assert not violations, (
        "a GTP weight was consumed from a buffer that did not hold its current gather "
        "(silently wrong weights):\n  " + "\n  ".join(violations)
    )


def _worker_ddp_grad_ready_counts(rank, world_size, port, repeated_layer=False, accumulate=False):
    """A weight consumed N times per forward fires DDP grad-ready N times, not once.

    Each consume finalizes the previous reduce-scatter, and every finalize calls the param's
    grad-ready hook. DDP absorbs that only because bucket completion compares the per-param
    count against a golden snapshot taken at the end of the first batch -- so the count has to
    be identical on every later iteration.

    Two requirements keep this separate from the other cases in this file: register_grad_ready
    asserts overlap_grad_reduce, and the golden gate is first evaluated on batch 2, hence three
    iterations. A desynchronized count makes finish_grad_sync raise, so completing the loop is
    itself an assertion.
    """
    import collections

    from megatron.core import parallel_state as ps
    from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
    from megatron.core.distributed import param_and_grad_buffer as pgb
    from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
        GTP_CONFIG,
        wait_for_gtp_grad_reduction_on_current_stream,
    )
    from megatron.core.tensor_parallel.gtp_api import classify_gtp_remat_chains
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

    saved_pad = GTP_CONFIG.pad_for_alignment
    orig_register = pgb._ParamAndGradBucketGroup.register_grad_ready
    try:
        GTP_CONFIG.pad_for_alignment = 0
        ps.destroy_model_parallel()
        ps.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1, gtp_remat_size=world_size
        )
        model_parallel_cuda_manual_seed(42)
        torch.manual_seed(42)

        model = _build_mtp_gpt_model(repeated_layer=repeated_layer, moe=False)
        classify_gtp_remat_chains([model])
        if not accumulate:
            for p in model.parameters():
                if isinstance(p, GTPShardedParam):
                    p._wgrad_accum_enabled = False
        name_of = {p: n for n, p in model.named_parameters()}

        counts = collections.Counter()

        def counting_register(self, param, *a, **k):
            counts[name_of.get(param, "?")] += 1
            return orig_register(self, param, *a, **k)

        pgb._ParamAndGradBucketGroup.register_grad_ready = counting_register

        ddp = DistributedDataParallel(
            model.config,
            DistributedDataParallelConfig(
                use_distributed_optimizer=False,
                overlap_grad_reduce=True,
                # fp32 main_grad vs bf16 activations selects the widening wgrad path; the bf16
                # default would exercise a path where accumulation never engages.
                grad_reduce_in_fp32=accumulate,
            ),
            model,
        )

        gen = torch.Generator(device='cuda').manual_seed(7)
        input_ids = torch.randint(0, VOCAB, (BATCH, SEQ), device='cuda', generator=gen)
        position_ids = torch.arange(SEQ, device='cuda').unsqueeze(0).expand(BATCH, SEQ)
        labels = torch.randint(0, VOCAB, (BATCH, SEQ), device='cuda', generator=gen)

        # 3 iterations: batch 1 records golden, batches 2 and 3 are compared against it.
        per_iter = []
        for _ in range(3):
            counts.clear()
            ddp.zero_grad_buffer()
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                loss = ddp(input_ids, position_ids, attention_mask=None, labels=labels).mean()
            loss.backward()
            # Production order: fence, then finish_grad_sync.
            wait_for_gtp_grad_reduction_on_current_stream()
            ddp.finish_grad_sync()  # raises if a bucket never reached its golden count
            torch.cuda.synchronize()
            per_iter.append(dict(counts))

        del model, ddp
        ps.destroy_model_parallel()
        GTPShardedParam._chain_state.clear()
        GTPShardedParam._recompute_chain_state.clear()
        GTPShardedParam._link_tables_flushed = False
    finally:
        pgb._ParamAndGradBucketGroup.register_grad_ready = orig_register
        GTP_CONFIG.pad_for_alignment = saved_pad

    if rank != 0:
        return

    # DDP's golden gate needs the count IDENTICAL every iteration, not equal to 1.
    expected = {
        "embedding.word_embeddings.weight": 1 if accumulate else 1 + MTP_NUM_LAYERS,
        "output_layer.weight": 1 if accumulate else 1 + MTP_NUM_LAYERS,
    }
    for name, exp in expected.items():
        got = [it.get(name, 0) for it in per_iter]
        print(f"[ddp-grad-ready] {name:38s} fires per iteration={got}", flush=True)
        assert got[0] == exp, f"{name}: {got[0]} grad-ready fires, expected {exp}"

    assert per_iter[1] == per_iter[0] and per_iter[2] == per_iter[0], (
        f"grad-ready counts vary across iterations {per_iter}; DDP's golden gate would never "
        f"match and the bucket would go unreduced"
    )


def _worker_fused_wgrad_returns_none(rank, world_size, port, repeated_layer=False):
    """Shared GTP weights expose only main_grad and match an independent non-GTP reference.

    All ranks use the same batch, so GTP's mean reduce-scatter needs no additional scaling.
    The non-GTP path accumulates BF16 .grad, while GTP widens GEMM outputs into FP32 main_grad;
    compare within the same 2e-2 relative-max-error bound as test_gtp_grad_correctness, rather
    than claiming bitwise equality across these different accumulation paths.
    """
    from megatron.core import parallel_state as ps
    from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
        GTP_CONFIG,
        reset_gtp_state,
    )
    from megatron.core.tensor_parallel.gtp_api import classify_gtp_remat_chains
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

    saved_pad = GTP_CONFIG.pad_for_alignment
    saved_per_token_loss = GTP_CONFIG.calculate_per_token_loss
    initial_weights = None
    grads = {}
    try:
        GTP_CONFIG.pad_for_alignment = 0
        GTP_CONFIG.calculate_per_token_loss = False
        for gtp_remat_size in (1, world_size):
            reset_gtp_state()
            ps.destroy_model_parallel()
            ps.initialize_model_parallel(
                tensor_model_parallel_size=1,
                pipeline_model_parallel_size=1,
                gtp_remat_size=gtp_remat_size,
            )
            model_parallel_cuda_manual_seed(42)
            torch.manual_seed(42)
            model = _build_mtp_gpt_model(repeated_layer, moe=False)
            if gtp_remat_size == 1:
                assert not any(
                    isinstance(parameter, GTPShardedParam) for parameter in model.parameters()
                )
                for parameter in model.parameters():
                    dist.broadcast(parameter.data, src=0)
                initial_weights = {
                    name: parameter.detach().clone() for name, parameter in model.named_parameters()
                }
            else:
                assert set(initial_weights) == dict(model.named_parameters()).keys()
                gtp_rank = ps.get_gtp_weight_remat_group().rank()
                for name, parameter in model.named_parameters():
                    full_weight = initial_weights[name]
                    if isinstance(parameter, GTPShardedParam):
                        shard_size = parameter.shape[0]
                        full_weight = full_weight[
                            gtp_rank * shard_size : (gtp_rank + 1) * shard_size
                        ]
                    assert parameter.shape == full_weight.shape, name
                    parameter.data.copy_(full_weight)
                    assert torch.equal(parameter.detach(), full_weight), name
                classify_gtp_remat_chains([model])

            shared = [
                (name, parameter)
                for name, parameter in model.named_parameters()
                if getattr(parameter, "zero_out_wgrad", False)
            ]
            assert shared, "MTP should tag the shared embedding weight"
            _forward_backward(model)
            if gtp_remat_size > 1:
                for name, parameter in shared:
                    assert isinstance(parameter, GTPShardedParam), name
                    assert parameter.grad is None, f"{name}: fused wgrad materialized .grad"
                    if hasattr(parameter, "grad_added_to_main_grad"):
                        assert parameter.grad_added_to_main_grad

            for parameter in model.parameters():
                if parameter.grad is not None and (
                    not getattr(parameter, "grad_added_to_main_grad", False)
                    or getattr(parameter, "zero_out_wgrad", False)
                ):
                    parameter.main_grad.add_(parameter.grad.to(parameter.main_grad.dtype))
            grads[gtp_remat_size] = _gathered_main_grads(model)
            for name, _ in shared:
                assert torch.isfinite(grads[gtp_remat_size][name]).all()
                assert torch.count_nonzero(grads[gtp_remat_size][name]) > 0
            del model
    finally:
        reset_gtp_state()
        ps.destroy_model_parallel()
        GTP_CONFIG.pad_for_alignment = saved_pad
        GTP_CONFIG.calculate_per_token_loss = saved_per_token_loss

    if rank != 0:
        return
    reference_grads, gtp_grads = grads[1], grads[world_size]
    assert reference_grads.keys() == gtp_grads.keys(), "param sets differ between phases"
    for name, reference_grad in reference_grads.items():
        gtp_grad = gtp_grads[name]
        assert reference_grad.shape == gtp_grad.shape, name
        assert torch.isfinite(reference_grad).all(), name
        assert torch.isfinite(gtp_grad).all(), name
        relative_error = (gtp_grad - reference_grad).abs().max().item() / (
            reference_grad.abs().max().item() + 1e-8
        )
        norm_ratio = (gtp_grad.norm() / (reference_grad.norm() + 1e-12)).item()
        print(
            f"[mtp-non-gtp] {name:55s} rel_max_err={relative_error:.3e} "
            f"norm_ratio(gtp/reference)={norm_ratio:.4f}",
            flush=True,
        )
        assert relative_error < 2e-2, (
            f"{name}: GTP main_grad differs from the non-GTP reference "
            f"(relative max error {relative_error:.3e}, norm ratio {norm_ratio:.4f})"
        )


class TestGTPMTP:
    def test_wgrad_accum_steady_state(self):
        # Every iteration takes the early flush using its own forward count.
        if torch.cuda.device_count() < 4:
            pytest.skip("Requires 4 CUDA devices")
        _run_distributed(_worker_wgrad_accum_matches_per_backward_rs, 4, False, False, False, 1, 3)

    def test_wgrad_accum_spans_microbatches(self):
        # finalize_model_grads runs once per ITERATION, so the accumulation window covers every
        # microbatch, not one.
        if torch.cuda.device_count() < 4:
            pytest.skip("Requires 4 CUDA devices")
        _run_distributed(_worker_wgrad_accum_matches_per_backward_rs, 4, False, False, False, 4)

    # symm = the zero-copy branch (--grad-reduce-in-bf16 + --gtp-remat-nccl-ub); default = the
    # epilogue-widening branch. Both must collapse the RS.
    @pytest.mark.parametrize("symm", [False, True], ids=["widen", "zerocopy"])
    @pytest.mark.parametrize("moe", [False, True], ids=["dense", "moe"])
    @pytest.mark.parametrize("repeated_layer", [False, True])
    def test_wgrad_accum_matches_per_backward_rs(self, repeated_layer, moe, symm):
        if torch.cuda.device_count() < 4:
            pytest.skip("Requires 4 CUDA devices")
        _run_distributed(_worker_wgrad_accum_matches_per_backward_rs, 4, repeated_layer, moe, symm)

    @pytest.mark.parametrize("moe", [False, True], ids=["dense", "moe"])
    @pytest.mark.parametrize("repeated_layer", [False, True])
    def test_gtp_mtp_runs_end_to_end(self, repeated_layer, moe):
        """GTP + MTP fwd+bwd must complete with finite loss and gradients.

        Before the shared-weight fix this raised ``KeyError: None`` from the deferred
        reduce-scatter finalize, because the embedding's backward runs out of chain order.
        """
        if torch.cuda.device_count() < 4:
            pytest.skip("Requires 4 CUDA devices")
        _run_distributed(_worker_runs_end_to_end, 4, repeated_layer, moe)

    @pytest.mark.parametrize("microbatches", [1, 3])
    @pytest.mark.parametrize("early_backward", [False, True], ids=["late_bwd", "early_bwd"])
    @pytest.mark.parametrize("moe", [False, True], ids=["dense", "moe"])
    @pytest.mark.parametrize("repeated_layer", [False, True])
    def test_mtp_shared_weight_grads_match_sync_reduce_scatter(
        self, repeated_layer, moe, early_backward, microbatches
    ):
        """MTP re-uses embedding/output_layer, so those weights get several backward passes.

        Guards a SILENT failure: a stale gather or a dropped or overwritten wgrad reduce-scatter
        trains on wrong gradients without raising, so only a numeric comparison catches it. The
        ``moe`` variant additionally puts the MTP layer's experts on the grouped fc1/fc2 chains,
        which prefetch one block ahead into a shape-keyed double buffer. Compared bit for bit
        against all-synchronous GTP on the planned iteration.
        """
        if torch.cuda.device_count() < 4:
            pytest.skip("Requires 4 CUDA devices")
        _run_distributed(
            _worker_shared_weight_grads, 4, repeated_layer, moe, early_backward, microbatches
        )

    def test_mtp_grads_match_sync_when_eh_proj_shares_rs_buffer(self):
        """eh_proj and the MTP attention output projection with one shape share an RS buffer key.

        That needs num_heads * kv_channels == 2 * hidden (asserted on the RS cache keys), and an FFN
        width unlike eh_proj's so no buffer parity separates eh_proj from its chain predecessor. eh_proj's
        depth-2 reduce-scatter stays pending across the whole depth-1 block, so the projection's
        depth-1 reduce-scatter must not write into that pending output.
        """
        if torch.cuda.device_count() < 4:
            pytest.skip("Requires 4 CUDA devices")
        shapes = dict(kv_channels=2 * HIDDEN // NUM_HEADS, ffn_hidden_size=3 * HIDDEN)
        # repeated_layer, moe, early_backward, microbatches, shapes
        _run_distributed(_worker_shared_weight_grads, 4, True, False, False, 1, shapes)

    @pytest.mark.parametrize("moe", [False, True], ids=["dense", "moe"])
    @pytest.mark.parametrize("repeated_layer", [False, True])
    def test_repeated_consume_reads_current_weight(self, repeated_layer, moe):
        """Every consume reads its weight's current gather across iterations: default plan,
        recording and planned, with the shards changed between them like an optimizer step.

        A consume may read a gather issued by an earlier consume and still resident in its buffer,
        so counting one all-gather per consume no longer holds after the first fence.
        """
        if torch.cuda.device_count() < 4:
            pytest.skip("Requires 4 CUDA devices")
        _run_distributed(_worker_repeated_consume_reads_current_weight, 4, repeated_layer, moe)

    @pytest.mark.parametrize("repeated_layer", [False, True])
    def test_ddp_grad_ready_counts_with_wgrad_accum(self, repeated_layer):
        """Collapsing 3 reduce-scatters into 1 also collapses grad-ready 3 -> 1; DDP must cope."""
        if torch.cuda.device_count() < 4:
            pytest.skip("Requires 4 CUDA devices")
        _run_distributed(_worker_ddp_grad_ready_counts, 4, repeated_layer, True)

    @pytest.mark.parametrize("repeated_layer", [False, True])
    def test_mtp_shared_weight_ddp_grad_ready_counts(self, repeated_layer):
        """A re-used weight fires DDP grad-ready once per consume, not once per iteration.

        Guards the DDP side of the repeated-backward finalize: bucket completion is gated on a
        golden per-param count, so that count must be stable across iterations.
        """
        if torch.cuda.device_count() < 4:
            pytest.skip("Requires 4 CUDA devices")
        _run_distributed(_worker_ddp_grad_ready_counts, 4, repeated_layer)

    @pytest.mark.parametrize("repeated_layer", [False, True])
    def test_mtp_fused_wgrad_returns_none(self, repeated_layer):
        """Shared MTP weights expose only main_grad, matching an independent non-GTP run."""
        if torch.cuda.device_count() < 4:
            pytest.skip("Requires 4 CUDA devices")
        _run_distributed(_worker_fused_wgrad_returns_none, 4, repeated_layer)
