# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The checkpoint converter builds the layers of each pipeline stage it loads or saves."""

import json
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

import megatron.training.checkpointing as checkpointing
from megatron.core import parallel_state
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.transformer_block import TransformerBlock
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.arguments import core_transformer_config_from_args, parse_args, validate_args
from megatron.training.state import TrainState
from tests.unit_tests.test_utilities import Utils

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))
sys.path.insert(0, os.path.join(_REPO_ROOT, 'tools', 'checkpoint'))

from loader_base import MegatronCheckpointLoaderBase
from saver_base import MegatronCheckpointSaverBase
from utils import initialize_checkpoint_converter_fake_process_groups

# Two pipeline stages with three decoder layers on the first and one on the last.
LAYER_SPLITS = {
    "layout": dict(pipeline_model_parallel_layout="Ettt|tL"),
    "uneven": dict(num_layers_in_first_pipeline_stage=3, num_layers_in_last_pipeline_stage=1),
}
STAGE_LAYER_NUMBERS = [[1, 2, 3], [4]]
# The command-line flags of a training run that saves each split.
SPLIT_FLAGS = {
    "layout": ["--pipeline-model-parallel-layout", "Ettt|tL"],
    "uneven": [
        "--decoder-first-pipeline-num-layers",
        "3",
        "--decoder-last-pipeline-num-layers",
        "1",
    ],
}


def _decoder_provider(split):
    """A model provider that builds the decoder as GPTModel does when given no collection."""
    config = TransformerConfig(
        num_layers=4,
        hidden_size=64,
        num_attention_heads=4,
        pipeline_model_parallel_size=2,
        pipeline_dtype=torch.float32,
        use_cpu_initialization=True,
        perform_initialization=False,
        **LAYER_SPLITS[split],
    )
    return _block_provider(config)


def _block_provider(config):
    """A model provider that builds a decoder block of ``config`` on the converter's groups."""

    def model_provider(pre_process=True, post_process=True):
        return TransformerBlock(
            config,
            get_gpt_layer_local_spec(),
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )

    return model_provider


def _set_up_converter_parallel_state():
    """Set up parallel_state as the converter does: rank overrides and fake groups, TP=1, PP=2."""
    parallel_state.destroy_model_parallel()
    parallel_state.set_tensor_model_parallel_world_size(1)
    parallel_state.set_pipeline_model_parallel_world_size(2)
    parallel_state.set_tensor_model_parallel_rank(0)
    parallel_state.set_pipeline_model_parallel_rank(0)
    initialize_checkpoint_converter_fake_process_groups(
        parallel_state, tensor_parallel_size=1, pipeline_parallel_size=2, expert_parallel_size=1
    )


def _loader_stage_layer_numbers(split):
    """Decoder layer numbers of each stage the loader builds, without loading any weights."""
    return _loaded_stage_layer_numbers(_decoder_provider(split))


def _loaded_stage_layer_numbers(model_provider):
    """Decoder layer numbers of each stage the loader builds with ``model_provider``."""
    loader = MegatronCheckpointLoaderBase(args=None, queue=None)
    loader.margs = SimpleNamespace(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=2,
        virtual_pipeline_model_parallel_size=None,
    )
    # initialize_megatron_env registers the run config; loading sets its checkpoint section to
    # fail on a missing checkpoint.
    run_config = SimpleNamespace(checkpoint=SimpleNamespace())
    with (
        mock.patch.object(checkpointing, "load_checkpoint"),
        mock.patch("megatron.training.get_train_state", return_value=TrainState()),
        mock.patch("megatron.training.global_vars.get_run_config", return_value=run_config),
    ):
        all_models, _, _ = loader.load_model_shards(model_provider, torch.float32)
    # all_models[pp_rank][vp_rank] lists the models of the stage's TP ranks.
    return [[layer.layer_number for layer in stage[0][0].layers] for stage in all_models]


def _saver_stage_layer_numbers(split):
    """Decoder layer numbers of each stage the saver builds and saves."""
    saver = MegatronCheckpointSaverBase(
        args=SimpleNamespace(
            target_tensor_parallel_size=1,
            target_pipeline_parallel_size=2,
            target_expert_parallel_size=1,
        ),
        queue=None,
    )
    saver.md = SimpleNamespace(iteration=1, params_dtype=torch.float32)
    # initialize_megatron_env sets these; saving copies the run's padded vocabulary size into
    # the arguments.
    saver.margs = SimpleNamespace()
    saver.cfg = SimpleNamespace(tokenizer=SimpleNamespace(padded_vocab_size=128))
    saver.model_provider = _decoder_provider(split)
    saver.models = saver.initialize_models()
    saved_models = {}

    def save_checkpoint(iteration, models, optimizer, opt_param_scheduler, **kwargs):
        saved_models[kwargs["pipeline_rank"]] = models[0]

    with (
        mock.patch.object(checkpointing, "save_checkpoint", save_checkpoint),
        mock.patch("megatron.training.get_train_state", return_value=TrainState(iteration=1)),
    ):
        saver.save_local_models_to_checkpoint()
    return [
        [layer.layer_number for layer in saved_models[pp].layers] for pp in sorted(saved_models)
    ]


@pytest.fixture
def converter_parallel_state():
    # As in the saver process, torch.distributed is initialized, so models see the fake groups.
    Utils.initialize_distributed()
    _set_up_converter_parallel_state()
    yield
    parallel_state.destroy_model_parallel()


@pytest.mark.parametrize("split", LAYER_SPLITS)
def test_loader_builds_each_pipeline_stage(converter_parallel_state, split):
    assert _loader_stage_layer_numbers(split) == STAGE_LAYER_NUMBERS


@pytest.mark.parametrize("split", LAYER_SPLITS)
def test_saver_builds_each_pipeline_stage(converter_parallel_state, split):
    assert _saver_stage_layer_numbers(split) == STAGE_LAYER_NUMBERS


def _save_source_checkpoint_args(load_dir, split, monkeypatch):
    """Save the rank-0 file of a legacy checkpoint with the arguments of the run that saved it.

    Reading a checkpoint's arguments reads only this file, so it holds no weights.
    """
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pretrain_gpt.py",
            "--num-layers",
            "4",
            "--hidden-size",
            "64",
            "--num-attention-heads",
            "4",
            "--seq-length",
            "32",
            "--max-position-embeddings",
            "32",
            "--micro-batch-size",
            "1",
            "--pipeline-model-parallel-size",
            "2",
            "--tokenizer-type",
            "NullTokenizer",
            "--vocab-size",
            "128",
            "--mock-data",
            *SPLIT_FLAGS[split],
        ],
    )
    train_args = parse_args()
    train_args.world_size = 2
    train_args = validate_args(train_args)
    checkpoint_name = checkpointing.get_checkpoint_name(
        str(load_dir), 1, pipeline_parallel=True, tensor_rank=0, pipeline_rank=0
    )
    os.makedirs(os.path.dirname(checkpoint_name))
    torch.save({"args": train_args, "checkpoint_version": 3.0, "iteration": 1}, checkpoint_name)
    with open(checkpointing.get_checkpoint_tracker_filename(str(load_dir)), "w") as tracker:
        tracker.write("1")


@pytest.mark.parametrize("split", LAYER_SPLITS)
def test_loader_builds_the_stages_of_the_source_checkpoint(
    converter_parallel_state, monkeypatch, tmp_path, split
):
    """The loader takes the layer split, with the pipeline size, from the checkpoint arguments."""
    _save_source_checkpoint_args(tmp_path, split, monkeypatch)
    loader = MegatronCheckpointLoaderBase(
        args=SimpleNamespace(
            load_dir=str(tmp_path), megatron_path=None, loader_transformer_impl="local"
        ),
        queue=mock.Mock(),
    )

    loader.parse_megatron_args()

    assert loader.margs.pipeline_model_parallel_size == 2
    config = core_transformer_config_from_args(loader.margs)
    assert _loaded_stage_layer_numbers(_block_provider(config)) == STAGE_LAYER_NUMBERS


def test_loader_process_builds_each_pipeline_stage():
    """The command-line loader runs in a process where torch.distributed is not initialized."""
    script = "\n".join(
        [
            "import json",
            "import torch",
            f"import {__name__} as t",
            "from utils import initialize_checkpoint_converter_distributed",
            "assert not torch.distributed.is_initialized()",
            "initialize_checkpoint_converter_distributed()",
            "t._set_up_converter_parallel_state()",
            "print(json.dumps({s: t._loader_stage_layer_numbers(s) for s in t.LAYER_SPLITS}))",
        ]
    )
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=_REPO_ROOT, capture_output=True, text=True, timeout=600
    )
    assert result.returncode == 0, result.stdout + result.stderr
    stage_layer_numbers = json.loads(result.stdout.strip().splitlines()[-1])
    assert stage_layer_numbers == {split: STAGE_LAYER_NUMBERS for split in LAYER_SPLITS}


def test_loader_process_reads_legacy_tracker(tmp_path):
    """After the loader's Gloo initialization, a legacy iteration tracker reads on CPU."""
    tracker = tmp_path / "latest_checkpointed_iteration.txt"
    tracker.write_text("12")
    script = "\n".join(
        [
            "import json",
            "import torch",
            "from megatron.training.checkpointing import read_metadata",
            "from utils import initialize_checkpoint_converter_distributed",
            "initialize_checkpoint_converter_distributed()",
            f"print(json.dumps(read_metadata({str(tracker)!r})))",
        ]
    )
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [os.path.join(_REPO_ROOT, "tools", "checkpoint"), env.get("PYTHONPATH")])
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=_REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1]) == [12, False]
