# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Regression tests for shared embedding ``zero_out_wgrad`` at PP > 1 (issue #1548)."""

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from megatron.core import parallel_state
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.models.common.embeddings.language_model_embedding import LanguageModelEmbedding
from megatron.core.models.common.language_module.language_module import LanguageModule
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel import ColumnParallelLinear, model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig


class _TinyTiedStageModel(LanguageModule):
    """Minimal ``LanguageModule`` with optional co-located embedding and output head."""

    def __init__(
        self,
        config: TransformerConfig,
        vocab_size: int,
        pre_process: bool,
        post_process: bool,
        share_embeddings_and_output_weights: bool,
        pg_collection: ProcessGroupCollection,
    ):
        super().__init__(config=config, pg_collection=pg_collection)
        self.pre_process = pre_process
        self.post_process = post_process
        self.share_embeddings_and_output_weights = share_embeddings_and_output_weights
        self.position_embedding_type = "learned_absolute"
        if self.pre_process:
            self.embedding = LanguageModelEmbedding(
                config=config,
                vocab_size=vocab_size,
                max_sequence_length=16,
                position_embedding_type="learned_absolute",
                tp_group=pg_collection.tp,
            )
        if self.post_process:
            self.output_layer = ColumnParallelLinear(
                config.hidden_size,
                vocab_size,
                config=config,
                init_method=config.init_method,
                bias=False,
                skip_bias_add=False,
                gather_output=True,
                skip_weight_param_allocation=(
                    self.pre_process and self.share_embeddings_and_output_weights
                ),
                tp_group=pg_collection.tp,
            )
        self.setup_embeddings_and_output_layer()

    def forward(self, input_ids: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        """Run embedding lookup followed by tied output projection."""
        hidden = self.embedding(input_ids=input_ids, position_ids=position_ids)
        logits, _ = self.output_layer(hidden, weight=self.shared_embedding_or_output_weight())
        return logits


class _FakeProcessGroup:
    """Minimal single-rank process-group stub for offline unit tests."""

    def __init__(self, rank: int = 0, world_size: int = 1):
        self._rank = rank
        self._world_size = world_size

    def rank(self) -> int:
        """Return this rank's position in the group."""
        return self._rank

    def size(self) -> int:
        """Return the number of ranks in the group."""
        return self._world_size


class _StubLanguageModule(LanguageModule):
    """Lightweight ``LanguageModule`` holding dummy embedding/output weights."""

    def __init__(
        self,
        config: TransformerConfig,
        pre_process: bool,
        post_process: bool,
        share_embeddings_and_output_weights: bool,
        pg_collection: ProcessGroupCollection,
    ):
        super().__init__(config=config, pg_collection=pg_collection)
        self.pre_process = pre_process
        self.post_process = post_process
        self.share_embeddings_and_output_weights = share_embeddings_and_output_weights
        if pre_process:
            self.embedding = torch.nn.Module()
            self.embedding.word_embeddings = torch.nn.Embedding(8, config.hidden_size)
        if post_process:
            self.output_layer = torch.nn.Linear(config.hidden_size, 8, bias=False)
            if pre_process and share_embeddings_and_output_weights:
                self.output_layer.weight = self.embedding.word_embeddings.weight
        self.setup_embeddings_and_output_layer()


@pytest.mark.parametrize(
    "pp_size,pre_process,post_process,tied,expected_flag",
    [
        # PP=1 always shares the weight on one stage when tied.
        (1, True, True, True, True),
        # PP>1 with both embedding and output head on the same stage (e.g. decoder_pp_size=1).
        (2, True, True, True, True),
        # PP>1 split stages must NOT set zero_out_wgrad.
        (2, True, False, True, False),
        (2, False, True, True, False),
        # Untied weights must NOT set zero_out_wgrad.
        (2, True, True, False, False),
        (1, True, True, False, False),
    ],
)
def test_setup_embeddings_sets_zero_out_wgrad_for_colocated_pp_stage(
    monkeypatch,
    pp_size: int,
    pre_process: bool,
    post_process: bool,
    tied: bool,
    expected_flag: bool,
):
    """``zero_out_wgrad`` is set whenever tied embedding and output share a stage."""
    cfg = TransformerConfig(
        num_layers=2,
        hidden_size=16,
        num_attention_heads=4,
        pipeline_model_parallel_size=pp_size,
        pipeline_dtype=torch.bfloat16 if pp_size > 1 else None,
    )
    pp_rank = 1 if (pp_size > 1 and post_process) else 0
    monkeypatch.setattr(
        "megatron.core.models.common.language_module.language_module.is_pp_first_stage",
        lambda _group: pp_rank == 0,
    )
    pg = ProcessGroupCollection(
        tp=_FakeProcessGroup(0, 1),
        cp=_FakeProcessGroup(0, 1),
        pp=_FakeProcessGroup(pp_rank, pp_size),
        embd=_FakeProcessGroup(pp_rank, pp_size) if pp_size > 1 else None,
    )
    if dist.is_initialized():
        # Avoid invoking real dist.all_reduce on our fake group when launched under torchrun.
        pg.embd = None
    model = _StubLanguageModule(
        config=cfg,
        pre_process=pre_process,
        post_process=post_process,
        share_embeddings_and_output_weights=tied,
        pg_collection=pg,
    )
    weight = model.shared_embedding_or_output_weight()
    assert getattr(weight, "zero_out_wgrad", False) is expected_flag


def _run_ddp_tied_stage_step(
    pp_size: int,
    tp_size: int,
    gradient_accumulation_fusion: bool,
) -> tuple[bool, bool, torch.Tensor | None]:
    """Run one forward+backward on a PP stage with ``pre_process=post_process=True``."""
    parallel_state.initialize_model_parallel(
        tensor_model_parallel_size=tp_size,
        pipeline_model_parallel_size=pp_size,
    )
    try:
        model_parallel_cuda_manual_seed(42)
        torch.manual_seed(42)
        pg = ProcessGroupCollection.use_mpu_process_groups()
        pp_rank = pg.pp.rank()
        is_decoder_stage = (pp_size == 1) or (pp_rank == pp_size - 1)

        cfg = TransformerConfig(
            num_layers=2,
            hidden_size=32,
            num_attention_heads=4,
            tensor_model_parallel_size=tp_size,
            pipeline_model_parallel_size=pp_size,
            pipeline_dtype=torch.bfloat16 if pp_size > 1 else None,
            bf16=True,
            params_dtype=torch.bfloat16,
            gradient_accumulation_fusion=gradient_accumulation_fusion,
            deterministic_mode=True,
        )
        model = (
            _TinyTiedStageModel(
                config=cfg,
                vocab_size=64,
                pre_process=True,
                post_process=is_decoder_stage,
                share_embeddings_and_output_weights=True,
                pg_collection=pg,
            )
            .cuda()
            .bfloat16()
        )
        weight = model.shared_embedding_or_output_weight()
        with torch.no_grad():
            torch.manual_seed(99 + pg.tp.rank())
            weight.copy_(torch.randn_like(weight) * 0.5)

        zero_out_flag = getattr(weight, "zero_out_wgrad", False)
        ddp_cfg = DistributedDataParallelConfig(
            grad_reduce_in_fp32=True,
            overlap_grad_reduce=False,
            use_distributed_optimizer=False,
        )
        ddp_model = DistributedDataParallel(
            config=cfg, ddp_config=ddp_cfg, module=model, pg_collection=pg
        )

        if not is_decoder_stage:
            return zero_out_flag, False, None

        torch.manual_seed(123)
        input_ids = torch.randint(0, 64, (2, 8), device="cuda")
        position_ids = torch.arange(8, device="cuda").unsqueeze(0).expand(2, -1)
        targets = torch.randint(0, 64, (2, 8), device="cuda")

        ddp_model.zero_grad_buffer()
        logits = ddp_model(input_ids, position_ids)
        loss = F.cross_entropy(logits.float().reshape(-1, 64), targets.reshape(-1))
        loss.backward()
        return (
            zero_out_flag,
            getattr(weight, "grad_added_to_main_grad", False),
            weight.main_grad.detach().clone(),
        )
    finally:
        parallel_state.destroy_model_parallel()


@pytest.mark.parametrize("tp_size", [1, 2])
def test_distributed_pp2_colocated_tied_embedding_preserves_embedding_grad(tp_size: int):
    """Verify fused DDP wgrad matches unfused reference when ``pre_process=post_process=True``."""
    if not dist.is_initialized():
        pytest.skip("Requires torch.distributed process group.")
    if dist.get_world_size() < 2 * tp_size:
        pytest.skip(f"Requires at least {2 * tp_size} ranks.")

    flag_pp1, _, grad_pp1_fused = _run_ddp_tied_stage_step(
        pp_size=1, tp_size=tp_size, gradient_accumulation_fusion=True
    )
    flag_unfused, _, grad_pp2_unfused = _run_ddp_tied_stage_step(
        pp_size=2, tp_size=tp_size, gradient_accumulation_fusion=False
    )
    flag_fused, added_flag, grad_pp2_fused = _run_ddp_tied_stage_step(
        pp_size=2, tp_size=tp_size, gradient_accumulation_fusion=True
    )

    assert flag_pp1 is True
    if grad_pp2_fused is None:
        # Encoder-only stage (PP rank 0, post_process=False) does not set zero_out_wgrad.
        assert flag_fused is False
        assert flag_unfused is False
    else:
        assert flag_fused is True
        assert flag_unfused is True
        assert added_flag is True
        torch.testing.assert_close(grad_pp2_fused, grad_pp2_unfused, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(grad_pp2_fused, grad_pp1_fused, atol=1e-4, rtol=1e-4)
