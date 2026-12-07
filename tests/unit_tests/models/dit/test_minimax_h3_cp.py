# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CP2 H3 output/gradient parity against an independent unsharded oracle.

Run with the standard multi-GPU torchrun unit-test runner. Extra ranks form
independent DP replicas with distinct inputs; no FSDP wrapper is used here.
"""

import os
import unittest
from dataclasses import replace

import torch
import torch.distributed as dist

from megatron.core.models.dit.context_parallel import shard_dit_batch
from megatron.core.models.dit.minimax_h3_spec import build_minimax_h3_model, get_minimax_h3_config
from megatron.core.process_groups_config import ProcessGroupCollection
from tests.unit_tests.models.dit.test_minimax_h3_model import (
    naive_forward,
    small_batch,
    transformer_config,
)
from tests.unit_tests.models.dit.test_minimax_h3_te import assert_similarity


def _loss_contribution(outputs, batch, video_elements, audio_elements):
    """Normalize local real rows by the complete unpartitioned document counts."""
    video, audio = outputs
    video_error = (video - batch.video_target).square()
    video_loss = (video_error * batch.video_loss_mask[:, None]).sum() / video_elements
    audio_loss = (audio - batch.audio_target).square().sum() / audio_elements
    return video_loss + audio_loss


@unittest.skipUnless(
    torch.cuda.is_available()
    and int(os.environ.get("WORLD_SIZE", "1")) >= 2
    and int(os.environ.get("WORLD_SIZE", "1")) % 2 == 0,
    "H3 CP parity requires an even CUDA world size of at least two",
)
class TestMiniMaxH3ContextParallel(unittest.TestCase):
    """Exercise real native TE p2p collectives, including replicated text gradients."""

    def setUp(self):
        from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
        from tests.unit_tests.test_utilities import Utils

        self.utils = Utils
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1, context_parallel_size=2
        )
        os.environ["NVTE_FLASH_ATTN"] = "0"
        os.environ["NVTE_FUSED_ATTN"] = "1"
        os.environ["NVTE_UNFUSED_ATTN"] = "0"
        model_parallel_cuda_manual_seed(123)
        torch.manual_seed(123)
        self.groups = ProcessGroupCollection.use_mpu_process_groups()

    def tearDown(self):
        self.utils.destroy_model_parallel()

    def test_odd_packed_documents_recompute_outputs_and_all_gradients(self):
        """Two unequal documents include padding and an empty rank-local video."""
        self._check_parity(single_document=False, recompute=True)

    def test_single_document_outputs_and_all_gradients(self):
        """A single CP-sharded document must retain THD and global padding metadata."""
        self._check_parity(single_document=True, recompute=False)

    def _check_parity(self, *, single_document, recompute):
        # Preserve the released head/RoPE widths while bounding test memory.
        c = get_minimax_h3_config(
            num_refiner_layers=1,
            in_channels=2,
            audio_in_channels=3,
            text_dim=32,
            freq_dim=32,
            time_embed_hidden_dim=64,
            time_embed_dim=64,
        )
        cfg = transformer_config(
            num_layers=2,
            hidden_size=128,
            num_attention_heads=4,
            kv_channels=128,
            ffn_hidden_size=256,
            implementation="transformer_engine",
            bf16=True,
            recompute=recompute,
        )
        cfg.context_parallel_size = 2
        cfg.cp_comm_type = "p2p"
        model = build_minimax_h3_model(cfg, c, self.groups).cuda()
        # TE initialization may select different DP RNG streams. Explicitly
        # share weights so DP gradients below describe one common model.
        for parameter in model.parameters():
            dist.broadcast(parameter.detach(), src=0)
        self.assertEqual(model.config.context_parallel_size, 2)
        self.assertEqual(model.token_refiner.config.context_parallel_size, 1)

        torch.manual_seed(456 + self.groups.dp.rank())
        batch_cpu = small_batch(c)
        if single_document:
            batch_cpu = replace(
                batch_cpu,
                cu_seqlens=torch.tensor([0, 13], dtype=torch.int32),
                max_seqlen=13,
                cu_seqlens_text=torch.tensor([0, 5], dtype=torch.int32),
                max_seqlen_text=5,
                token_counts=((5, 5, 3),),
            )
            # Independently enumerate the real modality rows in each rank's
            # [0:4]+[12:16] or [4:8]+[8:12] partition of the padded document.
            video_rows = ([0, 1], [2, 3, 4])
            audio_rows = ([2], [0, 1])
        else:
            # Per-document chunks are [0:2]+[6:8] and [2:4]+[4:6].
            # Both documents pad to eight rows. Rank zero owns no video rows.
            video_rows = ([], [0, 1, 2, 3, 4])
            audio_rows = ([1], [0, 2])
        cp_rank = self.groups.cp.rank()
        local_batch = shard_dit_batch(batch_cpu, 2, cp_rank).to("cuda")
        full_batch = batch_cpu.to("cuda")
        selected = [
            torch.tensor(rows[cp_rank], dtype=torch.long, device="cuda")
            for rows in (video_rows, audio_rows)
        ]
        if not single_document and cp_rank == 0:
            self.assertEqual(local_batch.hidden_states.shape[0], 0)
            self.assertEqual(local_batch.video_target.shape[0], 0)
        self.assertEqual(
            local_batch.encoder_hidden_states.shape, full_batch.encoder_hidden_states.shape
        )

        weights = {
            name: parameter.detach().clone().requires_grad_()
            for name, parameter in model.named_parameters()
        }
        actual = model(local_batch)
        expected = naive_forward(weights, full_batch, cfg, c)
        for index, (output, reference, rows) in enumerate(zip(actual, expected, selected)):
            assert_similarity(self, output, reference.index_select(0, rows), f"CP output {index}")

        video_elements = int(batch_cpu.video_loss_mask.sum()) * c.video_patch_dim
        audio_elements = batch_cpu.audio_target.numel()
        # The native pipeline schedule multiplies local loss by CP; averaging
        # parameter gradients across CP recovers the unsharded objective.
        local_loss = _loss_contribution(actual, local_batch, video_elements, audio_elements)
        reference_loss = _loss_contribution(expected, full_batch, video_elements, audio_elements)
        (2 * local_loss).backward()
        reference_loss.backward()
        reduced_loss = local_loss.detach().clone()
        dist.all_reduce(reduced_loss, group=self.groups.cp)
        torch.testing.assert_close(reduced_loss, reference_loss.detach(), rtol=1e-3, atol=1e-4)

        refiner_gradients = 0
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertIsNotNone(weights[name].grad, name)
            # Native FSDP accumulates/reduces gradients in FP32. Here perform
            # the same CP SUM followed by averaging explicitly, without FSDP.
            gradient = parameter.grad.float()
            dist.all_reduce(gradient, group=self.groups.cp)
            gradient /= self.groups.cp.size()
            reference = weights[name].grad.float()
            assert_similarity(self, gradient, reference, f"CP summed gradient {name}")
            if self.groups.dp.size() > 1:
                dist.all_reduce(gradient, group=self.groups.dp)
                dist.all_reduce(reference, group=self.groups.dp)
                gradient /= self.groups.dp.size()
                reference /= self.groups.dp.size()
                assert_similarity(self, gradient, reference, f"DP/CP gradient {name}")
            if name.startswith("token_refiner."):
                refiner_gradients += 1
        self.assertGreater(refiner_gradients, 0)


if __name__ == "__main__":
    unittest.main()
