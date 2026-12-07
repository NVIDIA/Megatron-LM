# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Bit-exact H3 TE attention/linear and packed-row modulation replay."""

from dataclasses import replace

import pytest
import torch

from megatron.core.models.dit.batch import DiTBatch
from megatron.core.models.dit.context_parallel import shard_dit_batch
from megatron.core.models.dit.minimax_h3_spec import build_minimax_h3_model, get_minimax_h3_config
from megatron.core.process_groups_config import ProcessGroupCollection
from tests.unit_tests.determinism.kernels.harness import (
    assert_module_replays_bit_exact,
    deterministic_algorithms,
    seeded,
)
from tests.unit_tests.models.dit.test_minimax_h3_model import transformer_config
from tests.unit_tests.test_utilities import Utils

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="H3 kernel replay requires CUDA"
)


def _replay_batch(c, *, device="cuda"):
    # Four packed documents, 4096 total rows: many rows accumulate onto each
    # timestep/modality vector, exposing ordering-sensitive index-select backward.
    text, video, audio, documents = 128, 768, 128, 4
    length = text + video + audio
    positions = torch.randint(0, 32, (length * documents, 3), device=device).float()
    text_ids, video_ids, audio_ids, tags, times = [], [], [], [], []
    for doc in range(documents):
        start = doc * length
        text_ids.extend(range(start, start + text))
        video_ids.extend(range(start + text, start + text + video))
        audio_ids.extend(range(start + text + video, start + length))
        tags.extend([1] * text + [0] * video + [2] * audio)
        times.extend([doc * 3 + 2] * text + [doc * 3] * video + [doc * 3 + 1] * audio)

    def tensor(values, dtype=torch.long):
        return torch.tensor(values, dtype=dtype, device=device)

    def inputs(rows, width):
        return torch.randn(rows, width, device=device, requires_grad=True)

    return DiTBatch(
        hidden_states=inputs(video * documents, c.video_patch_dim),
        audio_hidden_states=inputs(audio * documents, c.audio_in_channels),
        encoder_hidden_states=inputs(text * documents, c.text_dim),
        timestep=tensor([0.37, 0.83, 0.999] * documents, torch.float32).requires_grad_(),
        timestep_indices=tensor(times),
        token_tags=tensor(tags),
        position_ids=positions,
        video_indices=tensor(video_ids),
        audio_indices=tensor(audio_ids),
        text_indices=tensor(text_ids),
        cu_seqlens=tensor([i * length for i in range(documents + 1)], torch.int32),
        max_seqlen=length,
        cu_seqlens_text=tensor([i * text for i in range(documents + 1)], torch.int32),
        max_seqlen_text=text,
        video_target=torch.zeros(video * documents, c.video_patch_dim, device=device),
        audio_target=torch.zeros(audio * documents, c.audio_in_channels, device=device),
        video_loss_mask=torch.ones(video * documents, dtype=torch.bool, device=device),
        token_counts=((text, video, audio),) * documents,
    )


class _ReplayModel(torch.nn.Module):
    def __init__(self, model, batch):
        super().__init__()
        self.model = model
        self.batch = batch

    def forward(self, video, audio, text, timestep):
        batch = replace(
            self.batch,
            hidden_states=video,
            audio_hidden_states=audio,
            encoder_hidden_states=text,
            timestep=timestep,
        )
        video, audio = self.model(batch)
        # The harness differentiates the first output; combine both modalities
        # so every input and every trained parameter participates in replay.
        return torch.cat((video.flatten(), audio.flatten()))


@pytest.mark.parametrize("cp_size", [1, 2])
def test_minimax_h3_te_packed_replay(monkeypatch, cp_size):
    if Utils.world_size % cp_size:
        pytest.skip("H3 CP replay requires a world size divisible by the CP size")
    Utils.initialize_model_parallel(
        tensor_model_parallel_size=1, pipeline_model_parallel_size=1, context_parallel_size=cp_size
    )
    try:
        # Select the same packed fused-attention backend as the production recipe.
        monkeypatch.setenv("NVTE_FLASH_ATTN", "0")
        monkeypatch.setenv("NVTE_FUSED_ATTN", "1")
        monkeypatch.setenv("NVTE_UNFUSED_ATTN", "0")
        monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0")
        seeded()
        c = get_minimax_h3_config(
            num_refiner_layers=1, text_dim=128, time_embed_hidden_dim=256, time_embed_dim=128
        )
        cfg = transformer_config(
            num_layers=1,
            hidden_size=256,
            num_attention_heads=4,
            kv_channels=128,
            ffn_hidden_size=768,
            implementation="transformer_engine",
            bf16=True,
        )
        cfg.deterministic_mode = True
        cfg.context_parallel_size = cp_size
        cfg.cp_comm_type = "p2p"
        groups = ProcessGroupCollection.use_mpu_process_groups()
        model = build_minimax_h3_model(cfg, c, groups).cuda()
        batch = _replay_batch(c, device="cpu" if cp_size > 1 else "cuda")
        if cp_size > 1:
            batch = shard_dit_batch(batch, cp_size, groups.cp.rank()).to("cuda")
        inputs = (
            batch.hidden_states,
            batch.audio_hidden_states,
            batch.encoder_hidden_states,
            batch.timestep,
        )
        with deterministic_algorithms(True):
            assert_module_replays_bit_exact(
                _ReplayModel(model, batch),
                inputs,
                replays=3,
                contention=True,
                what=f"MiniMax H3 TE CP{cp_size} packed multimodal forward/backward",
            )
    finally:
        Utils.destroy_model_parallel()
