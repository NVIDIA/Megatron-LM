# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import gc
import weakref
from collections import namedtuple
from contextlib import contextmanager
from dataclasses import dataclass

import pytest
import torch
import torch.nn.functional as F

from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_block_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.pipeline_parallel.combined_1f1b import combined_1f1b_schedule_for_no_pipelining
from megatron.core.pipeline_parallel.schedules import (
    forward_backward_no_pipelining,
    forward_backward_pipelining_with_interleaving,
    get_tensor_device,
)
from megatron.core.pipeline_parallel.utils import ScheduleNode, ScheduleNodeInputWrapper
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.module import Float16Module
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils

_NamedOutputs = namedtuple("_NamedOutputs", ["log_probs", "entropy"])


class _TestScheduleNode(ScheduleNode):
    """ScheduleNode test double that omits event synchronization."""

    @contextmanager
    def stream_acquire_context(self, name=None):
        yield


def _copy_model_params(src, dst):
    """Copy all parameter values from ``src`` to ``dst`` without touching TE extra states."""
    with torch.no_grad():
        for (src_name, src_param), (dst_name, dst_param) in zip(
            src.named_parameters(), dst.named_parameters()
        ):
            assert src_name == dst_name
            dst_param.copy_(src_param)


def _build_gpt_model(config, pre_process=True, post_process=True, vp_stage=None):
    """Build a small BF16 GPTModel wrapped in Float16Module for parity tests."""
    spec = get_gpt_decoder_block_spec(config=config, use_transformer_engine=True, vp_stage=vp_stage)
    model = GPTModel(
        config=config,
        transformer_layer_spec=spec,
        vocab_size=128,
        max_sequence_length=32,
        pre_process=pre_process,
        post_process=post_process,
        vp_stage=vp_stage,
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
    )
    model = Float16Module(config, model).cuda()
    return model


def _make_microbatches(num_microbatches, seq_len=16, mbs=2, vocab_size=128):
    """Create deterministic per-microbatch inputs and caller-owned masks."""
    batches = []
    for mb_idx in range(num_microbatches):
        base = (torch.arange(seq_len, device="cuda") + mb_idx * 7) % vocab_size
        input_ids = base.unsqueeze(0).repeat(mbs, 1)
        labels = (input_ids + 1) % vocab_size
        position_ids = torch.arange(seq_len, device="cuda").unsqueeze(0).repeat(mbs, 1)
        attention_mask = torch.ones((mbs, 1, seq_len, seq_len), dtype=torch.bool, device="cuda")
        loss_mask = torch.ones((mbs, seq_len), dtype=torch.float32, device="cuda")
        loss_mask[:, -2:] = 0.0
        batches.append(
            {
                "input_ids": input_ids,
                "labels": labels,
                "position_ids": position_ids,
                "attention_mask": attention_mask,
                "loss_mask": loss_mask,
            }
        )
    return batches


def _make_logprob_entropy_processor(return_kind):
    """Build an output_processor returning log_probs and entropy in various containers."""

    def output_processor(**kwargs):
        logits, _ = kwargs["output_layer"](
            kwargs["hidden_states"],
            weight=kwargs["output_weight"],
            runtime_gather_output=kwargs["runtime_gather_output"],
        )
        logits = kwargs["scale_logits"](logits).transpose(0, 1).contiguous().float()
        log_probs_all = F.log_softmax(logits, dim=-1)
        token_logprobs = log_probs_all.gather(dim=-1, index=kwargs["labels"].unsqueeze(-1)).squeeze(
            -1
        )
        probs = log_probs_all.exp()
        entropy = -(probs * log_probs_all).sum(dim=-1)
        if return_kind == "dict":
            return {
                "log_probs": token_logprobs,
                "entropy": entropy,
                "unused_diff": token_logprobs * 0.5,
                "detached_stat": entropy.detach().clone(),
                "caller_mask": kwargs["loss_mask"],
                "meta": {"kind": "verl", "seq_len": token_logprobs.shape[-1]},
            }
        if return_kind == "namedtuple":
            return _NamedOutputs(token_logprobs.bfloat16(), entropy.bfloat16())
        if return_kind == "tuple":
            return (token_logprobs, entropy)
        if return_kind == "list":
            return [token_logprobs, entropy]
        if return_kind == "nested":
            return {
                "metrics": (token_logprobs, [entropy, None]),
                "unused": {"extra": entropy * 2.0, "tag": "skip"},
            }
        if return_kind == "tensor":
            return -(token_logprobs + 0.05 * entropy)
        raise ValueError(f"Unsupported return_kind: {return_kind}")

    return output_processor


def _make_loss_func(return_kind, loss_mask):
    """Build a loss callback consuming both log_probs and entropy."""

    def loss_func(model_output):
        if return_kind == "dict":
            assert model_output["meta"]["kind"] == "verl"
            assert model_output["caller_mask"] is not None
            per_token = -model_output["log_probs"] - 0.05 * model_output["entropy"]
        elif return_kind == "namedtuple":
            assert model_output.log_probs.dtype == model_output.entropy.dtype == torch.float32
            per_token = -model_output.log_probs - 0.05 * model_output.entropy
        elif return_kind == "tuple":
            assert isinstance(model_output, tuple) and len(model_output) == 2
            log_probs, entropy = model_output
            per_token = -log_probs - 0.05 * entropy
        elif return_kind == "list":
            assert isinstance(model_output, list) and len(model_output) == 2
            log_probs, entropy = model_output
            per_token = -log_probs - 0.05 * entropy
        elif return_kind == "nested":
            log_probs, entropy_list = model_output["metrics"]
            entropy = entropy_list[0]
            assert entropy_list[1] is None
            assert model_output["unused"]["tag"] == "skip"
            per_token = -log_probs - 0.05 * entropy
        elif return_kind == "tensor":
            per_token = model_output
        else:
            raise ValueError(f"Unsupported return_kind: {return_kind}")

        loss = (per_token * loss_mask).sum() / loss_mask.sum()
        return loss, {"loss": loss.detach()}

    return loss_func


@pytest.mark.skipif(not torch.cuda.is_available(), reason="ScheduleNode requires CUDA")
def test_schedule_node_structured_dict_unused_and_nondiff_leaves():
    """Structured dict outputs preserve gradients, ignore unused/non-diff leaves, and free inputs."""
    stream = torch.cuda.current_stream()
    weight_lp = torch.tensor([1.5, -0.5], device="cuda", requires_grad=True)
    weight_ent = torch.tensor([0.25, 2.0], device="cuda", requires_grad=True)
    caller_mask = torch.tensor([1.0, 0.5], device="cuda", requires_grad=False)
    cpu_indices = torch.tensor([0, 1], device="cpu", requires_grad=False)
    x = torch.tensor([2.0, 3.0], device="cuda", requires_grad=True)

    def producer(tensor):
        return {
            "log_probs": tensor * weight_lp,
            "entropy": tensor * weight_ent,
            "unused_diff": tensor * 7.0,
            "detached": (tensor * 3.0).detach(),
            "caller_mask": caller_mask,
            "cpu_indices": cpu_indices,
            "meta": "verl",
            "empty": None,
        }

    def consumer(outputs):
        assert outputs["meta"] == "verl"
        assert outputs["empty"] is None
        assert torch.equal(outputs["cpu_indices"], cpu_indices)
        return (outputs["log_probs"] * outputs["caller_mask"] + 0.5 * outputs["entropy"]).sum()

    # Reference ordinary autograd
    ref_x = x.detach().clone().requires_grad_(True)
    ref_w_lp = weight_lp.detach().clone().requires_grad_(True)
    ref_w_ent = weight_ent.detach().clone().requires_grad_(True)
    ref_loss = ((ref_x * ref_w_lp) * caller_mask + 0.5 * (ref_x * ref_w_ent)).sum()
    ref_loss.backward()

    prod_node = _TestScheduleNode(producer, stream=stream, event=None, name="producer")
    loss_node = _TestScheduleNode(
        consumer, stream=stream, event=None, free_input=True, name="loss_node"
    )

    structured_out = prod_node.forward(x)
    loss = loss_node.forward((structured_out,))

    # Differentiable leaves use 0-byte wrappers; non-diff/metadata leaves are not retained.
    saved_inputs = loss_node.inputs[0]
    for key in ("log_probs", "entropy", "unused_diff"):
        assert isinstance(saved_inputs[key], ScheduleNodeInputWrapper)
        assert saved_inputs[key].untyped_storage().nbytes() == 0
    for key in ("detached", "caller_mask", "cpu_indices", "meta", "empty"):
        assert saved_inputs[key] is None

    loss.backward()
    grad_dict = loss_node.get_grad()
    assert grad_dict["log_probs"] is not None
    assert grad_dict["entropy"] is not None
    assert grad_dict["unused_diff"] is None
    assert grad_dict["detached"] is None
    assert grad_dict["caller_mask"] is None
    assert grad_dict["meta"] is None

    loss_node._release_state()
    x_grad = prod_node.backward(grad_dict)

    assert torch.allclose(loss, ref_loss)
    assert torch.allclose(x_grad, ref_x.grad)
    assert torch.allclose(weight_lp.grad, ref_w_lp.grad)
    assert torch.allclose(weight_ent.grad, ref_w_ent.grad)
    # Caller-owned non-differentiable mask storage must remain completely intact.
    assert caller_mask.untyped_storage().nbytes() > 0
    assert torch.equal(caller_mask, torch.tensor([1.0, 0.5], device="cuda"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="ScheduleNode requires CUDA")
def test_schedule_node_structured_containers_and_aliased_leaves():
    """Tuple, list, namedtuple, nested containers, and aliased leaves all propagate grads."""
    stream = torch.cuda.current_stream()

    def _check_roundtrip(producer_fn, consumer_fn):
        x = torch.tensor([2.0, -1.5, 4.0], device="cuda", requires_grad=True)
        w = torch.tensor([0.5, 1.25, -2.0], device="cuda", requires_grad=True)

        ref_x = x.detach().clone().requires_grad_(True)
        ref_w = w.detach().clone().requires_grad_(True)
        ref_loss = consumer_fn(producer_fn(ref_x, ref_w))
        ref_loss.backward()

        prod_node = _TestScheduleNode(
            lambda t: producer_fn(t, w), stream=stream, event=None, name="prod"
        )
        loss_node = _TestScheduleNode(
            consumer_fn, stream=stream, event=None, free_input=True, name="loss"
        )
        out = prod_node.forward(x)
        loss = loss_node.forward((out,))
        loss.backward()
        b_grad = loss_node.get_grad()
        loss_node._release_state()
        x_grad = prod_node.backward(b_grad)

        assert torch.allclose(loss, ref_loss)
        assert torch.allclose(x_grad, ref_x.grad)
        assert torch.allclose(w.grad, ref_w.grad)

    # Plain tuple
    _check_roundtrip(lambda t, w: (t * w, t + 2.0 * w), lambda out: (out[0] + 0.3 * out[1]).sum())
    # List
    _check_roundtrip(lambda t, w: [t * w, t - w], lambda out: (out[0] * 2.0 - out[1]).sum())
    # NamedTuple
    _check_roundtrip(
        lambda t, w: _NamedOutputs(log_probs=t * w, entropy=t * t + w),
        lambda out: (-out.log_probs - 0.1 * out.entropy).sum(),
    )

    # Nested containers + aliased leaf tensor referenced under two keys
    def aliased_nested_producer(t, w):
        shared = t * w
        return {"pair": (shared, t + w), "alias": [shared, None], "tag": 42}

    _check_roundtrip(
        aliased_nested_producer,
        lambda out: (out["pair"][0] * 1.5 + out["pair"][1] * 0.25 + out["alias"][0] * 3.0).sum(),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="ScheduleNode requires CUDA")
def test_schedule_node_structured_no_grad_validation_and_device_lookup():
    """Verify forward_no_grad detaching, error validation, and get_tensor_device."""
    stream = torch.cuda.current_stream()
    x = torch.tensor([1.0, 2.0], device="cuda", requires_grad=True)

    # forward_no_grad detaches structured tensor leaves even when inner code enables grad.
    def reenable_grad(tensor):
        with torch.enable_grad():
            return {"a": tensor * 2.0, "b": [tensor + 1.0, "meta"]}

    no_grad_node = _TestScheduleNode(reenable_grad, stream=stream, event=None)
    no_grad_node.forward_no_grad = True
    detached_out = no_grad_node.forward(x)
    assert not detached_out["a"].requires_grad
    assert not detached_out["b"][0].requires_grad
    assert detached_out["b"][1] == "meta"

    # Top-level unsupported container raises TypeError rather than silently dropping grads.
    class _OpaqueOutput:
        def __init__(self, tensor):
            self.tensor = tensor

    bad_node = _TestScheduleNode(lambda obj: obj.tensor, stream=stream, event=None)
    with pytest.raises(TypeError, match="ScheduleNode inputs must be tensors"):
        bad_node.forward((_OpaqueOutput(x),))

    @dataclass
    class Extra:
        entropy: torch.Tensor

    with pytest.raises(TypeError, match="ScheduleNode inputs must be tensors"):
        bad_node.forward({"log_probs": x, "extra": Extra(x * 2)})

    # Partial gradients may be absent, but silently losing every edge breaks training.
    node = _TestScheduleNode(lambda t: t * 2, stream=stream, event=None)
    node.forward(x)
    with pytest.raises(RuntimeError, match="No gradient supplied"):
        node.backward(None)

    # Mismatched dict keys in backward raises ValueError.
    dict_node = _TestScheduleNode(lambda t: {"a": t * 2.0, "b": t * 3.0}, stream=stream, event=None)
    dict_node.forward(x)
    with pytest.raises(ValueError, match="must match output dict keys"):
        dict_node.backward({"wrong": torch.ones_like(x)})

    # get_tensor_device finds CUDA tensor even after leading non-tensor metadata.
    assert get_tensor_device({"meta": "tag", "log_probs": x}) == x.device
    assert get_tensor_device((None, "tag", [x])) == x.device


@pytest.mark.skipif(not torch.cuda.is_available(), reason="ScheduleNode requires CUDA")
def test_schedule_node_python_autograd_fn_and_view_survive_gc():
    """Python autograd.Function outputs (views via MakeViewlessTensor or custom kernels) survive GC."""
    stream = torch.cuda.current_stream()

    class _FusedScale(torch.autograd.Function):
        @staticmethod
        def forward(ctx, tensor):
            return tensor * 3.0

        @staticmethod
        def backward(ctx, grad_output):
            return grad_output * 3.0

    x = torch.randn((2, 4, 8), device="cuda", requires_grad=True)
    ref_x = x.detach().clone().requires_grad_(True)
    ref_out = {"view_leaf": ref_x[:, :, 0], "fused_leaf": _FusedScale.apply(ref_x[:, :, 1])}
    ref_loss = (ref_out["view_leaf"] + 0.5 * ref_out["fused_leaf"]).sum()
    ref_loss.backward()

    prod_node = _TestScheduleNode(
        lambda t: {"view_leaf": t[:, :, 0], "fused_leaf": _FusedScale.apply(t[:, :, 1])},
        stream=stream,
        event=None,
    )
    loss_node = _TestScheduleNode(
        lambda out: (out["view_leaf"] + 0.5 * out["fused_leaf"]).sum(),
        stream=stream,
        event=None,
        free_input=True,
    )

    out = prod_node.forward(x)
    out_refs = [weakref.ref(out["view_leaf"]), weakref.ref(out["fused_leaf"])]
    loss = loss_node.forward((out,))
    del out
    gc.collect()

    # Output tensors are GC'd immediately while their BackwardCFunction edges stay valid.
    assert out_refs[0]() is None
    assert out_refs[1]() is None

    loss.backward()
    b_grad = loss_node.get_grad()
    loss_node._release_state()
    x_grad = prod_node.backward(b_grad)
    torch.testing.assert_close(x_grad, ref_x.grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="ScheduleNode requires CUDA")
def test_structured_microbatch_outputs_not_retained_past_consumption():
    """Unused and non-differentiable microbatch leaves are released immediately after forward."""
    stream = torch.cuda.current_stream()
    x = torch.randn((4, 16), device="cuda", requires_grad=True)
    w = torch.randn((16, 16), device="cuda", requires_grad=True)
    unused_refs = []
    detached_refs = []

    def producer(tensor):
        lp = tensor @ w
        unused = torch.randn((64, 64), device="cuda", requires_grad=True) * 1.0
        detached = torch.randn((64, 64), device="cuda")
        unused_refs.append(weakref.ref(unused))
        detached_refs.append(weakref.ref(detached))
        return {"log_probs": lp, "unused": unused, "detached": detached}

    def consumer(outputs):
        return outputs["log_probs"].sum()

    prod_node = _TestScheduleNode(producer, stream=stream, event=None)
    loss_node = _TestScheduleNode(consumer, stream=stream, event=None, free_input=True)

    out = prod_node.forward(x)
    loss = loss_node.forward((out,))
    del out
    gc.collect()

    # Neither detached nor unused tensors are pinned by loss_node across the fwd->bwd gap.
    assert detached_refs[0]() is None
    assert unused_refs[0]() is None

    loss.backward()
    b_grad = loss_node.get_grad()
    loss_node._release_state()
    x_grad = prod_node.backward(b_grad)
    assert x_grad is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Combined 1F1B requires CUDA")
@pytest.mark.parametrize("return_kind", ["dict", "tuple", "namedtuple", "list", "nested", "tensor"])
def test_combined_1f1b_gpt_structured_output_parity(return_kind):
    """Combined 1F1B matches ordinary forward/backward for structured output processors."""
    Utils.initialize_model_parallel(1, 1)
    try:
        model_parallel_cuda_manual_seed(42)
        config = TransformerConfig(
            num_layers=2,
            hidden_size=64,
            ffn_hidden_size=128,
            num_attention_heads=4,
            use_cpu_initialization=True,
            bf16=True,
            params_dtype=torch.bfloat16,
            pipeline_dtype=torch.bfloat16,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            num_moe_experts=4,
            moe_router_topk=2,
            moe_token_dispatcher_type="alltoall",
            moe_grouped_gemm=True,
            add_bias_linear=False,
        )
        num_microbatches = 4
        batches = _make_microbatches(num_microbatches)
        output_processor = _make_logprob_entropy_processor(return_kind)

        # Reference ordinary forward_backward_no_pipelining
        torch.manual_seed(42)
        model_ref = _build_gpt_model(config)
        model_comb = _build_gpt_model(config)
        _copy_model_params(model_ref, model_comb)

        def ref_forward_step(data_iter, model):
            batch = next(data_iter)
            out = model(
                input_ids=batch["input_ids"],
                position_ids=batch["position_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
                loss_mask=batch["loss_mask"],
                output_processor=output_processor,
            )
            return out, _make_loss_func(return_kind, batch["loss_mask"])

        ref_losses = forward_backward_no_pipelining(
            forward_step_func=ref_forward_step,
            data_iterator=iter(batches),
            model=model_ref,
            num_microbatches=num_microbatches,
            seq_length=16,
            micro_batch_size=2,
        )
        ref_grads = {
            name: param.grad.detach().clone()
            for name, param in model_ref.named_parameters()
            if param.grad is not None
        }

        # Combined 1F1B schedule on identical weights and microbatches
        def comb_forward_step(data_iter, model, return_schedule_plan=False):
            assert return_schedule_plan
            batch = next(data_iter)
            plan = model.build_schedule_plan(
                input_ids=batch["input_ids"],
                position_ids=batch["position_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
                loss_mask=batch["loss_mask"],
                output_processor=output_processor,
            )
            return plan, _make_loss_func(return_kind, batch["loss_mask"])

        comb_losses, _ = combined_1f1b_schedule_for_no_pipelining(
            forward_step_func=comb_forward_step,
            data_iterator=iter(batches),
            model=model_comb,
            num_microbatches=num_microbatches,
            input_tensor=None,
            output_tensor_grad=None,
            forward_data_store=[],
            config=config,
            collect_non_loss_data=False,
            first_val_step=False,
            forward_only=False,
            no_sync_func=torch.enable_grad,
            total_num_tokens=torch.zeros([], dtype=torch.int, device="cuda"),
            check_first_val_step=lambda is_first: is_first,
        )

        assert len(comb_losses) == len(ref_losses) == num_microbatches
        for ref_item, comb_item in zip(ref_losses, comb_losses):
            torch.testing.assert_close(comb_item["loss"], ref_item["loss"], rtol=1e-4, atol=1e-4)

        comb_grads = {
            name: param.grad.detach().clone()
            for name, param in model_comb.named_parameters()
            if param.grad is not None
        }
        assert comb_grads.keys() == ref_grads.keys()
        for name in ref_grads:
            torch.testing.assert_close(
                comb_grads[name],
                ref_grads[name],
                rtol=2e-2,
                atol=2e-2,
                msg=f"Gradient mismatch for {name} (return_kind={return_kind})",
            )

        # Caller-owned loss masks must stay untouched after combined 1F1B storage release.
        for batch in batches:
            assert batch["loss_mask"].untyped_storage().nbytes() > 0
            assert batch["loss_mask"][:, -2:].sum().item() == 0.0
            assert batch["loss_mask"][:, :-2].sum().item() == float(2 * 14)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.skipif(
    not torch.cuda.is_available() or Utils.world_size < 2,
    reason="MoE EP overlap combined 1F1B test requires at least 2 GPUs",
)
def test_combined_1f1b_moe_ep_overlap_structured_output_parity():
    """Structured output_processor matches ordinary forward/backward with MoE EP overlap."""
    ep_size = 2
    Utils.initialize_model_parallel(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        expert_model_parallel_size=ep_size,
    )
    try:
        model_parallel_cuda_manual_seed(123)
        common_kwargs = dict(
            num_layers=2,
            hidden_size=64,
            ffn_hidden_size=128,
            num_attention_heads=4,
            use_cpu_initialization=True,
            bf16=True,
            params_dtype=torch.bfloat16,
            pipeline_dtype=torch.bfloat16,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            num_moe_experts=4,
            moe_router_topk=2,
            moe_token_dispatcher_type="alltoall",
            expert_model_parallel_size=ep_size,
            moe_grouped_gemm=True,
            add_bias_linear=False,
        )
        config_ref = TransformerConfig(**common_kwargs, overlap_moe_expert_parallel_comm=False)
        config_comb = TransformerConfig(**common_kwargs, overlap_moe_expert_parallel_comm=True)

        num_microbatches = 4
        batches = _make_microbatches(num_microbatches)
        output_processor = _make_logprob_entropy_processor("dict")

        torch.manual_seed(123)
        model_ref = _build_gpt_model(config_ref)
        model_comb = _build_gpt_model(config_comb)
        _copy_model_params(model_ref, model_comb)

        def ref_forward_step(data_iter, model):
            batch = next(data_iter)
            out = model(
                input_ids=batch["input_ids"],
                position_ids=batch["position_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
                loss_mask=batch["loss_mask"],
                output_processor=output_processor,
            )
            return out, _make_loss_func("dict", batch["loss_mask"])

        ref_losses = forward_backward_no_pipelining(
            forward_step_func=ref_forward_step,
            data_iterator=iter(batches),
            model=model_ref,
            num_microbatches=num_microbatches,
            seq_length=16,
            micro_batch_size=2,
        )
        ref_grads = {
            name: param.grad.detach().clone()
            for name, param in model_ref.named_parameters()
            if param.grad is not None
        }

        def comb_forward_step(data_iter, model, return_schedule_plan=False):
            assert return_schedule_plan
            batch = next(data_iter)
            plan = model.build_schedule_plan(
                input_ids=batch["input_ids"],
                position_ids=batch["position_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
                loss_mask=batch["loss_mask"],
                output_processor=output_processor,
            )
            return plan, _make_loss_func("dict", batch["loss_mask"])

        comb_losses = forward_backward_no_pipelining(
            forward_step_func=comb_forward_step,
            data_iterator=iter(batches),
            model=model_comb,
            num_microbatches=num_microbatches,
            seq_length=16,
            micro_batch_size=2,
        )
        assert len(comb_losses) == len(ref_losses) == num_microbatches
        for ref_item, comb_item in zip(ref_losses, comb_losses):
            torch.testing.assert_close(comb_item["loss"], ref_item["loss"], rtol=1e-3, atol=1e-3)

        comb_grads = {
            name: param.grad.detach().clone()
            for name, param in model_comb.named_parameters()
            if param.grad is not None
        }
        assert comb_grads.keys() == ref_grads.keys()
        for name in ref_grads:
            torch.testing.assert_close(
                comb_grads[name],
                ref_grads[name],
                rtol=2e-2,
                atol=2e-2,
                msg=f"MoE EP overlap gradient mismatch for {name}",
            )
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.skipif(
    not torch.cuda.is_available() or Utils.world_size < 4,
    reason="Interleaved PP+VPP+EP overlap combined 1F1B test requires at least 4 GPUs",
)
def test_combined_1f1b_pp_vpp_ep_overlap_structured_output_parity():
    """Structured output_processor works with interleaved PP+VPP+EP overlap and keeps P2P intact."""
    pp_size = 2
    vp_size = 2
    ep_size = 2
    Utils.initialize_model_parallel(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=pp_size,
        virtual_pipeline_model_parallel_size=vp_size,
        expert_model_parallel_size=ep_size,
    )
    try:
        model_parallel_cuda_manual_seed(77)
        pg_collection = ProcessGroupCollection.use_mpu_process_groups()
        pp_rank = torch.distributed.get_rank(pg_collection.pp)

        common_kwargs = dict(
            num_layers=4,
            hidden_size=64,
            ffn_hidden_size=128,
            num_attention_heads=4,
            use_cpu_initialization=True,
            bf16=True,
            params_dtype=torch.bfloat16,
            pipeline_dtype=torch.bfloat16,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            pipeline_model_parallel_size=pp_size,
            virtual_pipeline_model_parallel_size=vp_size,
            num_moe_experts=4,
            moe_router_topk=2,
            moe_token_dispatcher_type="alltoall",
            expert_model_parallel_size=ep_size,
            moe_grouped_gemm=True,
            add_bias_linear=False,
        )
        config_ref = TransformerConfig(**common_kwargs, overlap_moe_expert_parallel_comm=False)
        config_comb = TransformerConfig(**common_kwargs, overlap_moe_expert_parallel_comm=True)

        num_microbatches = 4
        batches = _make_microbatches(num_microbatches)
        output_processor = _make_logprob_entropy_processor("dict")

        def _build_chunks(cfg):
            chunks = []
            for vp_stage in range(vp_size):
                pre = pp_rank == 0 and vp_stage == 0
                post = pp_rank == (pp_size - 1) and vp_stage == (vp_size - 1)
                chunks.append(
                    _build_gpt_model(cfg, pre_process=pre, post_process=post, vp_stage=vp_stage)
                )
            return chunks

        torch.manual_seed(77 + pp_rank)
        models_ref = _build_chunks(config_ref)
        models_comb = _build_chunks(config_comb)
        for ref_chunk, comb_chunk in zip(models_ref, models_comb):
            _copy_model_params(ref_chunk, comb_chunk)

        def ref_forward_step(data_iter, model):
            batch = next(data_iter)
            out = model(
                input_ids=batch["input_ids"],
                position_ids=batch["position_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
                loss_mask=batch["loss_mask"],
                output_processor=output_processor,
            )
            return out, _make_loss_func("dict", batch["loss_mask"])

        ref_losses = forward_backward_pipelining_with_interleaving(
            forward_step_func=ref_forward_step,
            data_iterator=[iter(batches) for _ in range(vp_size)],
            model=models_ref,
            num_microbatches=num_microbatches,
            seq_length=16,
            micro_batch_size=2,
        )
        ref_grads = [
            {
                name: param.grad.detach().clone()
                for name, param in chunk.named_parameters()
                if param.grad is not None
            }
            for chunk in models_ref
        ]

        def comb_forward_step(data_iter, model, return_schedule_plan=False):
            assert return_schedule_plan
            batch = next(data_iter)
            plan = model.build_schedule_plan(
                input_ids=batch["input_ids"],
                position_ids=batch["position_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
                loss_mask=batch["loss_mask"],
                output_processor=output_processor,
            )
            return plan, _make_loss_func("dict", batch["loss_mask"])

        comb_losses = forward_backward_pipelining_with_interleaving(
            forward_step_func=comb_forward_step,
            data_iterator=[iter(batches) for _ in range(vp_size)],
            model=models_comb,
            num_microbatches=num_microbatches,
            seq_length=16,
            micro_batch_size=2,
        )

        if pp_rank == pp_size - 1:
            assert len(comb_losses) == len(ref_losses) == num_microbatches
            for ref_item, comb_item in zip(ref_losses, comb_losses):
                torch.testing.assert_close(
                    comb_item["loss"], ref_item["loss"], rtol=1e-3, atol=1e-3
                )
        else:
            assert comb_losses == [] and ref_losses == []

        for vp_stage, chunk in enumerate(models_comb):
            comb_grads = {
                name: param.grad.detach().clone()
                for name, param in chunk.named_parameters()
                if param.grad is not None
            }
            assert comb_grads.keys() == ref_grads[vp_stage].keys()
            for name in ref_grads[vp_stage]:
                torch.testing.assert_close(
                    comb_grads[name],
                    ref_grads[vp_stage][name],
                    rtol=2e-2,
                    atol=2e-2,
                    msg=f"PP+VPP+EP overlap grad mismatch on pp_rank={pp_rank} vp={vp_stage} {name}",
                )
    finally:
        Utils.destroy_model_parallel()
