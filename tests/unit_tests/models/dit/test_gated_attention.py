# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Native TE learned-sink attention against independent dense softmax forward/backward."""

import os
import unittest

import torch
import torch.distributed as dist

from megatron.core.models.dit.gated_attention import GatedGroupedAttention
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.enums import AttnBackend, AttnMaskType
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.models.dit.test_minimax_h3_te import assert_similarity


def _dense_grouped_attention(hidden, tags, weights, boundaries, eps):
    """Independent grouped projections/norms with dense learned-sink softmax."""

    def linear(value, name):
        matrices = weights[name + ".weight"].chunk(3)
        result = value.new_zeros((value.shape[0], matrices[0].shape[0]))
        for tag, matrix in enumerate(matrices):
            rows = torch.where(tags == tag)[0]
            result = result.index_copy(
                0,
                rows,
                torch.nn.functional.linear(value[rows].to(matrix.dtype), matrix).to(value.dtype),
            )
        return result

    def norm(value, name, fp32=False):
        scale = weights[name + ".weight"].view(3, -1)[tags]
        if value.ndim == 3:
            scale = scale[:, None]
        output = value.float() * torch.rsqrt(value.float().square().mean(-1, keepdim=True) + eps)
        output = output * (scale + 1)
        return output if fp32 else output.to(value.dtype)

    normalized = norm(hidden, "pre_norm")
    gates = linear(normalized, "linear_g").view(-1, 24, 1)
    q, k, v = linear(normalized, "linear_qkv").chunk(3, -1)
    q = norm(q.view(-1, 24, 128), "q_norm", fp32=True).bfloat16()
    k = norm(k.view(-1, 24, 128), "k_norm", fp32=True).bfloat16()
    v = v.view(-1, 24, 128)
    output = torch.zeros_like(q)
    for start, end in boundaries:
        logits = torch.einsum("qhd,khd->hqk", q[start:end].float(), k[start:end].float()) * (
            128**-0.5
        )
        sink = weights["core_attention.softmax_offset"][:, None, None].expand(-1, end - start, 1)
        probability = torch.cat((logits, sink), -1).softmax(-1)[..., :-1]
        value = torch.einsum("hqk,khd->qhd", probability, v[start:end].float()).bfloat16()
        output = output.index_copy(0, torch.arange(start, end, device=hidden.device), value)
    return linear((output * gates.sigmoid()).flatten(1), "linear_proj")


@unittest.skipUnless(torch.cuda.is_available(), "Learned-sink parity requires one CUDA GPU")
class TestLearnedSinkAttention(unittest.TestCase):
    """Use torchrun with one process; no global model-parallel fallback is needed."""

    @classmethod
    def setUpClass(cls):
        if int(os.environ.get("WORLD_SIZE", "1")) != 1:
            raise RuntimeError("Run learned-sink parity with torchrun --nproc-per-node=1")
        if "RANK" not in os.environ and not dist.is_initialized():
            raise RuntimeError("Run learned-sink parity through torchrun --standalone")
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
        cls.owns_group = not dist.is_initialized()
        if cls.owns_group:
            dist.init_process_group("nccl")
        cls.groups = ProcessGroupCollection(tp=dist.group.WORLD, cp=dist.group.WORLD)

    @classmethod
    def tearDownClass(cls):
        if cls.owns_group:
            dist.destroy_process_group()

    def test_learned_sink_packed_forward_and_all_gradients(self):
        torch.manual_seed(193)
        config = TransformerConfig(
            num_layers=1,
            hidden_size=3072,
            num_attention_heads=24,
            num_query_groups=24,
            kv_channels=128,
            ffn_hidden_size=512,
            transformer_impl="transformer_engine",
            attention_backend=AttnBackend.fused,
            bf16=True,
            params_dtype=torch.bfloat16,
            hidden_dropout=0,
            attention_dropout=0,
            gradient_accumulation_fusion=False,
            cuda_graph_impl="none",
        )
        attention = GatedGroupedAttention(config, 3, self.groups, 1).cuda().core_attention
        with torch.no_grad():
            attention.softmax_offset.copy_(torch.linspace(-0.7, 1.1, 24, device="cuda"))
        query, key, value = [
            torch.randn(13, 24, 128, dtype=torch.bfloat16, device="cuda", requires_grad=True)
            for _ in range(3)
        ]
        reference = [tensor.detach().clone().requires_grad_(True) for tensor in (query, key, value)]
        sink = attention.softmax_offset.detach().clone().requires_grad_(True)
        cu = torch.tensor([0, 5, 13], dtype=torch.int32, device="cuda")
        packed = PackedSeqParams(
            qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_q=8, max_seqlen_kv=8
        )
        actual = attention(
            query,
            key,
            value,
            attention_mask=None,
            attn_mask_type=AttnMaskType.no_mask,
            packed_seq_params=packed,
        ).reshape_as(query)
        pieces = []
        q, k, v = reference
        for start, end in ((0, 5), (5, 13)):
            logits = torch.einsum("qhd,khd->hqk", q[start:end].float(), k[start:end].float()) * (
                128**-0.5
            )
            sink_logits = sink[:, None, None].expand(-1, end - start, 1)
            probabilities = torch.cat((logits, sink_logits), -1).softmax(-1)[..., :-1]
            pieces.append(torch.einsum("hqk,khd->qhd", probabilities, v[start:end].float()))
        expected = torch.cat(pieces).bfloat16()
        assert_similarity(self, actual, expected, "learned sink forward")
        upstream = torch.randn_like(actual)
        actual.backward(upstream)
        expected.backward(upstream)
        for name, left, right in zip(("query", "key", "value"), (query, key, value), reference):
            assert_similarity(self, left.grad, right.grad, name + " gradient")
        self.assertEqual(attention.softmax_offset.dtype, torch.float32)
        self.assertIsNotNone(attention.softmax_offset.grad)
        self.assertGreater(sink.grad.abs().sum().item(), 0)
        assert_similarity(self, attention.softmax_offset.grad, sink.grad, "sink gradient")
        tensor_keys = {
            name
            for name, tensor in attention.state_dict().items()
            if isinstance(tensor, torch.Tensor) and not name.endswith("_extra_state")
        }
        self.assertEqual(tensor_keys, {"softmax_offset"})


@unittest.skipUnless(torch.cuda.is_available(), "Context-parallel sink parity requires CUDA")
class TestContextParallelLearnedSink(unittest.TestCase):
    """Two-rank zigzag attention with odd document lengths and padded modality rows."""

    @classmethod
    def setUpClass(cls):
        if int(os.environ.get("WORLD_SIZE", "1")) != 2:
            raise RuntimeError("Run CP sink parity with torchrun --nproc-per-node=2")
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
        cls.owns_group = not dist.is_initialized()
        if cls.owns_group:
            dist.init_process_group("nccl")
        rank = dist.get_rank()
        for member in range(2):
            group = dist.new_group([member])
            if member == rank:
                cls.tp_group = group
        cls.groups = ProcessGroupCollection(tp=cls.tp_group, cp=dist.group.WORLD)

    @classmethod
    def tearDownClass(cls):
        if cls.owns_group:
            dist.destroy_process_group()

    def test_padded_zigzag_sink_output_input_and_sink_gradients(self):
        torch.manual_seed(487)
        config = TransformerConfig(
            num_layers=1,
            hidden_size=3072,
            num_attention_heads=24,
            num_query_groups=24,
            kv_channels=128,
            ffn_hidden_size=512,
            transformer_impl="transformer_engine",
            attention_backend=AttnBackend.fused,
            bf16=True,
            params_dtype=torch.bfloat16,
            hidden_dropout=0,
            attention_dropout=0,
            context_parallel_size=2,
            attention_cp_layout="zigzag",
            gradient_accumulation_fusion=False,
            cuda_graph_impl="none",
        )
        attention = GatedGroupedAttention(config, 3, self.groups, 1).cuda().core_attention
        with torch.no_grad():
            attention.softmax_offset.copy_(torch.linspace(-0.7, 1.1, 24, device="cuda"))
        full = [
            torch.randn(16, 24, 128, dtype=torch.bfloat16).cuda().requires_grad_(True)
            for _ in range(3)
        ]
        # Each padded document has four chunks; rank r owns chunks r and (3-r).
        rank = dist.get_rank()
        local_indices = torch.tensor(
            [
                base + offset
                for base in (0, 8)
                for start in (2 * rank, 2 * (3 - rank))
                for offset in range(start, start + 2)
            ],
            device="cuda",
        )
        local = [
            value.index_select(0, local_indices).detach().requires_grad_(True) for value in full
        ]
        cu = torch.tensor([0, 5, 12], dtype=torch.int32, device="cuda")
        padded = torch.tensor([0, 8, 16], dtype=torch.int32, device="cuda")
        packed = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=cu,
            cu_seqlens_kv=cu,
            cu_seqlens_q_padded=padded,
            cu_seqlens_kv_padded=padded,
            max_seqlen_q=8,
            max_seqlen_kv=8,
            pad_between_seqs=True,
        )
        actual = attention(
            *local,
            attention_mask=None,
            attn_mask_type=AttnMaskType.no_mask,
            packed_seq_params=packed,
        ).reshape_as(local[0])
        sink = attention.softmax_offset.detach().clone().requires_grad_(True)
        q, k, v = full
        expected = torch.zeros_like(q)
        valid = torch.zeros(16, dtype=torch.bool, device="cuda")
        for start, end in ((0, 5), (8, 15)):
            scores = torch.einsum("qhd,khd->hqk", q[start:end].float(), k[start:end].float()) * (
                128**-0.5
            )
            scores = torch.cat((scores, sink[:, None, None].expand(-1, end - start, 1)), -1)
            probabilities = scores.softmax(-1)[..., :-1]
            piece = torch.einsum("hqk,khd->qhd", probabilities, v[start:end].float()).bfloat16()
            indices = torch.arange(start, end, device="cuda")
            expected = expected.index_copy(0, indices, piece)
            valid[start:end] = True
        local_valid = valid.index_select(0, local_indices)
        assert_similarity(
            self,
            actual[local_valid],
            expected.index_select(0, local_indices)[local_valid],
            "CP2 sink output",
        )
        upstream = torch.randn(16, 24, 128, dtype=torch.bfloat16).cuda()
        (
            actual[local_valid] * upstream.index_select(0, local_indices)[local_valid]
        ).sum().backward()
        (expected[valid] * upstream[valid]).sum().backward()
        for name, left, right in zip(("query", "key", "value"), local, full):
            assert_similarity(
                self,
                left.grad,
                right.grad.index_select(0, local_indices),
                "CP2 " + name + " gradient",
            )
        # Native FSDP reduces replicated parameters over DP x CP; do that sum explicitly here.
        native_sink_gradient = attention.softmax_offset.grad.clone()
        dist.all_reduce(native_sink_gradient, group=dist.group.WORLD)
        assert_similarity(self, native_sink_gradient, sink.grad, "CP2 replicated sink gradient")

    def test_full_grouped_wrapper_matches_dense_oracle(self):
        """Exercise production packing/gating and every projection on released head geometry."""
        torch.manual_seed(701)
        config = TransformerConfig(
            num_layers=1,
            hidden_size=3072,
            num_attention_heads=24,
            num_query_groups=24,
            kv_channels=128,
            ffn_hidden_size=8192,
            transformer_impl="transformer_engine",
            attention_backend=AttnBackend.fused,
            bf16=True,
            params_dtype=torch.bfloat16,
            hidden_dropout=0,
            attention_dropout=0,
            context_parallel_size=2,
            attention_cp_layout="zigzag",
            gradient_accumulation_fusion=False,
            layernorm_epsilon=3e-6,
            cuda_graph_impl="none",
        )
        module = GatedGroupedAttention(config, 3, self.groups, 1).cuda()
        with torch.no_grad():
            module.core_attention.softmax_offset.copy_(torch.linspace(-0.7, 1.1, 24, device="cuda"))
        full = torch.randn(16, 3072, dtype=torch.bfloat16).cuda().requires_grad_(True)
        tags = torch.arange(16, device="cuda") % 3
        rank = dist.get_rank()
        indices = torch.tensor(
            [
                base + offset
                for base in (0, 8)
                for start in (2 * rank, 2 * (3 - rank))
                for offset in range(start, start + 2)
            ],
            device="cuda",
        )
        hidden = full.index_select(0, indices).detach().requires_grad_(True)
        cu = torch.tensor([0, 5, 12], dtype=torch.int32, device="cuda")
        padded = torch.tensor([0, 8, 16], dtype=torch.int32, device="cuda")
        # Identity coordinates isolate wrapper projection/norm/gate and native CP attention.
        rotary = (torch.zeros(8, 48, device="cuda"), torch.ones(8, 48, device="cuda"))
        actual = module(hidden, tags[indices], rotary, cu, 8, padded)
        weights = {
            name: value.detach().clone().requires_grad_(True)
            for name, value in module.named_parameters()
        }
        expected = _dense_grouped_attention(full, tags, weights, ((0, 5), (8, 15)), 3e-6)
        valid = torch.tensor([i < 5 or 8 <= i < 15 for i in range(16)], device="cuda")
        local_valid = valid[indices]
        assert_similarity(
            self, actual[local_valid], expected[indices][local_valid], "CP2 wrapper output"
        )
        upstream = torch.randn(16, 3072, dtype=torch.bfloat16).cuda()
        (actual[local_valid] * upstream[indices][local_valid]).sum().backward()
        (expected[valid] * upstream[valid]).sum().backward()
        assert_similarity(self, hidden.grad, full.grad[indices], "CP2 wrapper input gradient")
        for name, parameter in module.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            gradient = parameter.grad.float()
            dist.all_reduce(gradient, group=dist.group.WORLD)
            assert_similarity(self, gradient, weights[name].grad, name + " CP2 gradient")


if __name__ == "__main__":
    unittest.main()
