# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""``cfg.data.dataloader.build_on_every_rank`` on 8 GPUs (TP2 x PP4).

MLM's GPT provider builds the datasets on tensor-parallel rank 0 of the first and last pipeline
stages. With the field set it builds them, and a loader, on every tensor-parallel rank and pipeline
stage, so the VLM forward step, which reads its own batch on every rank, runs on the middle stages.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from megatron.core import mpu
from megatron.core.datasets.gpt_dataset import GPTDatasetConfig, MockGPTDataset
from megatron.core.datasets.utils import compile_helpers
from megatron.core.timers import Timers
from megatron.training import global_vars
from megatron.training.config import DataConfig, DataloaderConfig
from megatron.training.config.training_config import TokenizerConfig
from megatron.training.datasets import providers
from megatron.training.datasets.data_samplers import build_pretraining_data_loader
from megatron.training.forward_steps import vlm_step
from megatron.training.utils import is_first_or_last_pipeline_stage
from megatron.training.vocab_utils import build_tokenizer_and_pad_vocab_size
from tests.unit_tests.test_utilities import Utils

TP_SIZE, PP_SIZE = 2, 4
SEQ_LENGTH = 32


@pytest.fixture
def model_parallel(request):
    if Utils.world_size % (TP_SIZE * PP_SIZE):
        pytest.skip(f"needs a multiple of {TP_SIZE * PP_SIZE} ranks, got {Utils.world_size}")
    Utils.initialize_model_parallel(
        tensor_model_parallel_size=TP_SIZE,
        pipeline_model_parallel_size=PP_SIZE,
        virtual_pipeline_model_parallel_size=getattr(request, "param", None),
    )
    yield
    Utils.destroy_model_parallel()


@pytest.mark.parametrize("model_parallel", [None, 2], indirect=True, ids=["vp1", "vp2"])
@pytest.mark.parametrize("build_on_every_rank", [False, True])
def test_every_rank_builds_the_dataset_when_asked(model_parallel, build_on_every_rank):
    """Every tensor-parallel rank and pipeline (and virtual) stage builds with the field; without
    it, tensor-parallel rank 0 of the first and last stages does."""
    tp_rank = mpu.get_tensor_model_parallel_rank()
    run_config = SimpleNamespace(
        model=SimpleNamespace(
            transformer=SimpleNamespace(
                sequence_packing_scheduler=None,
                pipeline_model_parallel_layout=None,
                mtp_num_layers=None,
            )
        ),
        data=SimpleNamespace(dataloader=SimpleNamespace(build_on_every_rank=build_on_every_rank)),
    )
    vp_size = mpu.get_virtual_pipeline_model_parallel_world_size()
    with patch.object(global_vars, "get_run_config", return_value=run_config):
        for vp_stage in [None] if vp_size is None else range(vp_size):
            built = providers.is_dataset_built_on_rank(vp_stage=vp_stage)
            expected = build_on_every_rank or (
                tp_rank == 0 and is_first_or_last_pipeline_stage(vp_stage)
            )
            stage = (tp_rank, mpu.get_pipeline_model_parallel_rank(), vp_stage)
            assert built is expected, stage


@pytest.mark.parametrize("build_on_every_rank", [False, True])
def test_vlm_step_reads_gpt_data_on_every_stage(
    model_parallel, run_config, monkeypatch, build_on_every_rank
):
    """MLM's GPT provider and loader feed the VLM step on the middle stages and on tensor-parallel
    rank 1 only with the field set; the ranks of the replica then read the same samples."""
    if torch.distributed.get_rank() == 0:
        compile_helpers()
    torch.distributed.barrier()
    run_config.train.micro_batch_size = 1
    run_config.rerun_state_machine.check_for_nan_in_loss = False
    run_config.rerun_state_machine.check_for_spiky_loss = False
    run_config.data = DataConfig(
        dataset=GPTDatasetConfig(
            random_seed=1234,
            sequence_length=SEQ_LENGTH,
            reset_position_ids=False,
            reset_attention_mask=False,
            eod_mask_loss=False,
            create_attention_mask=False,
            split="9999,8,2",
        ),
        dataloader=DataloaderConfig(num_workers=0, build_on_every_rank=build_on_every_rank),
    )
    run_config.data.finalize()
    assert run_config.data.dataset_type is MockGPTDataset
    tokenizer = build_tokenizer_and_pad_vocab_size(
        TokenizerConfig(tokenizer_type="NullTokenizer", vocab_size=128), 128, TP_SIZE
    )
    run_config.data.bind_tokenizer(tokenizer)
    monkeypatch.setattr(vlm_step, "get_timers", lambda: Timers(0, "minmax"))

    # Every rank enters the builder, as megatron.training.api.pretrain's provider does.
    train, _, _ = providers.build_gpt_datasets((8, 0, 0), data_config=run_config.data)
    first, last = mpu.is_pipeline_first_stage(), mpu.is_pipeline_last_stage()
    built = build_on_every_rank or (mpu.get_tensor_model_parallel_rank() == 0 and (first or last))
    assert (train is not None) is built
    loader = build_pretraining_data_loader(train, 0)
    iterator = None if loader is None else iter(loader)

    class StageModel(torch.nn.Module):
        pre_process, post_process = first, last

        def forward(self, input_ids, position_ids, attention_mask, labels, loss_mask):
            self.inputs = input_ids, labels
            return torch.ones(input_ids.shape, device=input_ids.device)

    model = StageModel()
    if not built:
        with pytest.raises(ValueError, match="build_on_every_rank"):
            vlm_step.forward_step(iterator, model)
        return
    output, loss_func = vlm_step.forward_step(iterator, model)
    input_ids, labels = model.inputs
    assert input_ids.is_cuda and input_ids.shape == (1, SEQ_LENGTH)
    # Labels only on the output stage.
    assert (labels is not None) is last
    if last:
        loss, count, _ = loss_func(output)
        assert count > 0 and loss == count
    if build_on_every_rank:
        # The tensor-parallel ranks and pipeline stages of a replica read the same sample.
        group = mpu.get_model_parallel_group()
        gathered = [
            torch.empty_like(input_ids) for _ in range(torch.distributed.get_world_size(group))
        ]
        torch.distributed.all_gather(gathered, input_ids, group=group)
        assert all(torch.equal(other, input_ids) for other in gathered)
