# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Check TP reader ownership and VLM batch contents across pipeline stages."""

from functools import partial

import pytest
import torch

from megatron.core import mpu
from megatron.core.datasets.gpt_dataset import GPTDatasetConfig, MockGPTDataset
from megatron.core.datasets.utils import compile_helpers
from megatron.core.timers import Timers
from megatron.training import api, global_vars
from megatron.training.config import DataConfig, DataloaderConfig
from megatron.training.config.training_config import TokenizerConfig
from megatron.training.datasets.data_samplers import build_pretraining_data_loader
from megatron.training.datasets.providers import bind_recipe_dataset_provider
from megatron.training.forward_steps import llm_step, vlm_step
from megatron.training.vocab_utils import build_tokenizer_and_pad_vocab_size
from tests.unit_tests.test_utilities import Utils

TP_SIZE, PP_SIZE = 2, 4
SEQ_LENGTH = 32


@pytest.fixture
def model_parallel():
    if Utils.world_size % (TP_SIZE * PP_SIZE):
        pytest.skip(f"needs a multiple of {TP_SIZE * PP_SIZE} ranks, got {Utils.world_size}")
    Utils.initialize_model_parallel(
        tensor_model_parallel_size=TP_SIZE, pipeline_model_parallel_size=PP_SIZE
    )
    yield
    Utils.destroy_model_parallel()


@pytest.mark.parametrize(
    "forward_step, is_vlm",
    [
        (vlm_step.forward_step, True),
        (partial(vlm_step.forward_step), True),
        (llm_step.forward_step, False),
    ],
    ids=["vlm_step", "vlm_step_partial", "llm_step"],
)
def test_pretrain_selects_tp_readers_for_each_pipeline_stage(
    model_parallel, run_config, monkeypatch, forward_step, is_vlm
):
    if torch.distributed.get_rank() == 0:
        compile_helpers()
    torch.distributed.barrier()
    run_config.model.seq_length = SEQ_LENGTH
    run_config.train.micro_batch_size = 1
    run_config.rerun_state_machine.check_for_nan_in_loss = False
    run_config.rerun_state_machine.check_for_spiky_loss = False
    run_config.tokenizer = TokenizerConfig(tokenizer_type="NullTokenizer", vocab_size=128)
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
        dataloader=DataloaderConfig(num_workers=0),
    )
    run_config.data.finalize()
    assert run_config.data.dataset_type is MockGPTDataset
    tokenizer = build_tokenizer_and_pad_vocab_size(run_config.tokenizer, 128, TP_SIZE)
    run_config.data.bind_tokenizer(tokenizer)
    monkeypatch.setattr(vlm_step, "get_timers", lambda: Timers(0, "minmax"))
    providers = []
    monkeypatch.setattr(
        api,
        "pretrain_loop",
        lambda config, provider, model_type, step, **kw: providers.append(
            bind_recipe_dataset_provider(provider, type(config.data.dataset), config.data, step)
        ),
    )

    # pretrain registers the run config itself.
    monkeypatch.setattr(global_vars, "_GLOBAL_RUN_CONFIG", None)
    api.pretrain(run_config, forward_step)
    (provider,) = providers
    # Every rank calls the provider, as the training loop does.
    train, _, _ = provider((8, 0, 0))
    first, last = mpu.is_pipeline_first_stage(), mpu.is_pipeline_last_stage()
    built = mpu.get_tensor_model_parallel_rank() == 0 and (is_vlm or first or last)
    assert (train is not None) is built
    loader = build_pretraining_data_loader(train, 0)
    if not is_vlm:
        return  # The native GPT reader rule is checked above.

    def sample_with_image():
        sample = next(iter(loader))
        sample["visual_inputs"] = {
            "pixel_values": torch.arange(12, dtype=torch.float32).reshape(1, 3, 2, 2),
            "image_grid_thw": torch.tensor([[1, 2, 2]]),
        }
        yield sample

    iterator = sample_with_image() if built else None

    class StageModel(torch.nn.Module):
        pre_process, post_process = first, last

        def forward(
            self,
            input_ids,
            position_ids,
            attention_mask,
            labels,
            loss_mask,
            image_grid_thw,
            pixel_values=None,
        ):
            assert image_grid_thw.tolist() == [[1, 2, 2]]
            if self.pre_process:
                assert pixel_values.flatten().tolist() == list(range(12))
            else:
                assert pixel_values is None
            self.inputs = input_ids, labels
            return torch.ones(input_ids.shape, device=input_ids.device)

    model = StageModel()
    output, loss_func = vlm_step.forward_step(iterator, model)
    input_ids, labels = model.inputs
    assert input_ids.is_cuda and input_ids.shape == (1, SEQ_LENGTH)
    # Labels only on the output stage.
    assert (labels is not None) is last
    if last:
        loss, count, _ = loss_func(output)
        assert count > 0 and loss == count
    # The tensor-parallel ranks and pipeline stages of a replica read the same sample.
    group = mpu.get_model_parallel_group()
    gathered = [torch.empty_like(input_ids) for _ in range(torch.distributed.get_world_size(group))]
    torch.distributed.all_gather(gathered, input_ids, group=group)
    assert all(torch.equal(other, input_ids) for other in gathered)
