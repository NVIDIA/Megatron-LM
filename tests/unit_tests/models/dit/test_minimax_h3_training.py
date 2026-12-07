# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Behavioral CPU coverage for H3 loss normalization and native model construction."""

import argparse
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock, patch, sentinel

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data.datapipes.map import SequenceWrapper

from megatron.core.datasets.utils import Split
from megatron.core.models.dit.batch import prepare_dit_batch
from megatron.core.models.dit.config import DiTConfig, DiTDataLayout
from megatron.core.models.dit.loss import dit_loss
from megatron.core.models.dit.minimax_h3_spec import (
    get_minimax_h3_config,
    get_minimax_h3_model_spec,
    get_minimax_h3_spec,
)
from megatron.core.models.dit.noise import DiTNoiseConfig, sample_noise_level
from megatron.core.optimizer import OptimizerConfig
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.training.argument_utils import (
    dit_config_from_args,
    dit_data_config_from_args,
    dit_training_config_from_args,
)
from megatron.training.config.container import PretrainConfigContainer
from megatron.training.config.dataset_config import DataloaderConfig
from megatron.training.config.dit import DiTDataConfig, DiTTrainingConfig
from megatron.training.config.training_config import CheckpointConfig, LoggerConfig, SchedulerConfig
from megatron.training.models.base import ModelConfig
from megatron.training.models.dit import DiTModelConfig
from megatron.training.theoretical_memory_usage import report_theoretical_memory
from pretrain_dit import (
    _parse_dit_args,
    add_dit_args,
    forward_step,
    get_batch,
    main,
    train_valid_test_datasets_provider,
)
from tests.unit_tests.models.dit.data_utils import make_dit_sample
from tests.unit_tests.models.dit.test_minimax_h3_model import (
    small_batch,
    small_h3_config,
    transformer_config,
)


def _dit_cli_parser():
    """Register the native options used by the focused DiT argument tests."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", nargs="+")
    parser.add_argument("--context-parallel-size", type=int, default=1)
    for name in (
        "num-layers",
        "hidden-size",
        "num-attention-heads",
        "kv-channels",
        "ffn-hidden-size",
        "seq-length",
        "max-position-embeddings",
    ):
        parser.add_argument(f"--{name}", type=int)
    parser.add_argument("--norm-epsilon", type=float, default=1e-5)
    parser.add_argument("--rotary-base", type=int, default=10000)
    parser.add_argument("--normalization", default="LayerNorm")
    parser.add_argument("--swiglu", action="store_true")
    parser.add_argument("--mock-data", action="store_true")
    parser.add_argument("--data-path", nargs="*")
    parser.add_argument("--yaml-cfg")
    parser.add_argument("--use-checkpoint-args", action="store_true")
    parser.set_defaults(
        full_validation=False, use_torch_fsdp2=False, use_megatron_fsdp=False, eval_iters=0
    )
    return parser


def _dit_cli_argv(config, runtime, *, spec, seq_length):
    """Supply tunable architecture values; the selected spec owns its data layout."""
    options = {
        "num-layers": runtime.num_layers,
        "hidden-size": runtime.hidden_size,
        "num-attention-heads": runtime.num_attention_heads,
        "kv-channels": runtime.kv_channels,
        "ffn-hidden-size": runtime.ffn_hidden_size,
        "seq-length": seq_length,
        "max-position-embeddings": seq_length,
        "rotary-base": int(config.rope_theta),
        "norm-epsilon": runtime.layernorm_epsilon,
        "dit-num-refiner-layers": config.num_refiner_layers,
        "dit-in-channels": config.in_channels,
        "dit-audio-in-channels": config.audio_in_channels,
        "dit-text-dim": config.text_dim,
        "dit-patch-size": config.patch_size,
        "dit-freq-dim": config.freq_dim,
        "dit-time-embed-hidden-dim": config.time_embed_hidden_dim,
        "dit-time-embed-dim": config.time_embed_dim,
        "dit-rope-dims": config.rope_dims,
    }
    argv = ["pretrain_dit.py", "--spec", *spec, "--data-path", "unused-cache-root"]
    for name, value in options.items():
        argv.append(f"--{name}")
        argv.extend(str(item) for item in (value if isinstance(value, tuple) else (value,)))
    return argv


def _h3_cli_argv(*, seq_length=38144):
    """Explicit model architecture with a real dataset root."""
    argv = _dit_cli_argv(
        get_minimax_h3_config(),
        transformer_config(
            num_layers=50,
            hidden_size=5376,
            num_attention_heads=56,
            kv_channels=128,
            ffn_hidden_size=14336,
        ),
        spec=("megatron.core.models.dit.minimax_h3_spec", "get_minimax_h3_spec"),
        seq_length=seq_length,
    )
    argv += [
        "--normalization",
        "RMSNorm",
        "--swiglu",
        "--dit-video-shift",
        "12",
        "--dit-audio-shift",
        "3",
    ]
    return argv


class _IndependentDiTModel(torch.nn.Module):
    """A scalar model that exercises native specification construction without H3."""

    def __init__(self, scale, **kwargs):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(float(scale)))
        self.build_options = kwargs

    def forward(self, inputs):
        """Apply a scale with an independent closed-form gradient."""
        return inputs * self.scale


def _uneven_dp_worker(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        c = small_h3_config()
        batch = small_batch(c)
        # Unequal counts on each rank detect the biased mean-of-rank-means.
        nv, na = ((2, 3), (5, 1))[rank]
        batch = replace(
            batch,
            video_target=torch.full((nv, 2), float(rank + 1)),
            audio_target=torch.full((na, 3), float(3 - rank)),
            video_loss_mask=torch.ones(nv, dtype=torch.bool),
        )
        parameter = torch.tensor(0.25, requires_grad=True)
        outputs = (parameter.expand(nv, 2), (2 * parameter).expand(na, 3))
        loss, report = dit_loss(batch, outputs, dist.group.WORLD)
        loss.backward()
        grad = parameter.grad.clone()
        dist.all_reduce(grad)
        grad /= 2  # Native DDP/FSDP gradient averaging.
        reference = torch.tensor(0.25, requires_grad=True)
        video_targets = torch.cat((torch.ones(2, 2), torch.full((5, 2), 2.0)))
        audio_targets = torch.cat((torch.full((3, 3), 3.0), torch.full((1, 3), 2.0)))
        expected = (reference - video_targets).square().mean()
        expected = expected + (2 * reference - audio_targets).square().mean()
        expected.backward()
        torch.testing.assert_close(grad, reference.grad)
        for key, target, prediction in (
            ("video loss", video_targets, reference.detach()),
            ("audio loss", audio_targets, 2 * reference.detach()),
        ):
            pair = report[key]
            dist.all_reduce(pair)
            torch.testing.assert_close(pair[0] / pair[1], (prediction - target).square().mean())
    finally:
        dist.destroy_process_group()


def _cp_batch_and_outputs(model, dp_rank, cp_rank, microbatch):
    """Shard a synthetic sample after a replicated prefix, like H3's text refiner."""
    # Include unequal lengths, no local video/audio, and one wholly empty loss shard.
    shard_sizes_by_microbatch = (
        (((2, 0), (0, 3)), ((1, 2), (4, 1))),
        (((0, 0), (3, 1)), ((2, 0), (0, 4))),
    )
    shard_sizes = shard_sizes_by_microbatch[microbatch][dp_rank]
    nv, na = (sum(sizes[modality] for sizes in shard_sizes) for modality in (0, 1))
    inputs = torch.arange((nv + na) * 2, dtype=torch.float32).view(-1, 2) / 7
    features = model["refiner"](inputs + dp_rank + microbatch / 3).tanh()
    video_target = torch.arange(nv * 2, dtype=torch.float32).view(nv, 2) / 11 + dp_rank
    audio_target = torch.arange(na * 3, dtype=torch.float32).view(na, 3) / 13 + microbatch
    mask = torch.arange(nv) != 0  # A conditioning row contributes no video objective.
    video_slice, audio_slice = slice(None), slice(None)
    if cp_rank is not None:
        video_start = sum(sizes[0] for sizes in shard_sizes[:cp_rank])
        audio_start = sum(sizes[1] for sizes in shard_sizes[:cp_rank])
        video_slice = slice(video_start, video_start + shard_sizes[cp_rank][0])
        audio_slice = slice(audio_start, audio_start + shard_sizes[cp_rank][1])
    batch = SimpleNamespace(
        video_target=video_target[video_slice],
        audio_target=audio_target[audio_slice],
        video_loss_mask=mask[video_slice],
    )
    # Always execute both heads, including empty slices, to keep all parameter gradients.
    outputs = (
        model["video"](features[:nv][video_slice]),
        model["audio"](features[nv:][audio_slice]),
    )
    return batch, outputs


def _context_parallel_loss_worker(rank, rendezvous, dp_size):
    """Compare native scheduler scaling plus DP/CP averaging with a full-data oracle."""
    from megatron.core.pipeline_parallel.schedules import forward_step_calc_loss
    from megatron.training.training import _reduce_microbatch_losses

    cp_size, num_microbatches = 2, 2
    world_size = dp_size * cp_size
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world_size)
    try:
        dp_groups = [
            dist.new_group(ranks=list(range(cp_rank, world_size, cp_size)))
            for cp_rank in range(cp_size)
        ]
        dp_rank, cp_rank = divmod(rank, cp_size)
        torch.manual_seed(1234)
        model = torch.nn.ModuleDict(
            {
                "refiner": torch.nn.Linear(2, 3),
                "video": torch.nn.Linear(3, 2),
                "audio": torch.nn.Linear(3, 3),
            }
        )
        reference = deepcopy(model)
        reports = []
        expected_pairs = {name: torch.zeros(2) for name in ("video loss", "audio loss")}
        for microbatch in range(num_microbatches):
            batch, outputs = _cp_batch_and_outputs(model, dp_rank, cp_rank, microbatch)
            local_loss = partial(
                dit_loss, batch, dp_group=dp_groups[cp_rank], dp_cp_group=dist.group.WORLD
            )
            # Exercise the actual native two-item loss path: C / accumulation_steps.
            scheduled_loss, _ = forward_step_calc_loss(
                model=model,
                output_tensor=outputs,
                loss_func=local_loss,
                config=SimpleNamespace(calculate_per_token_loss=False, timers=None),
                vp_stage=None,
                collect_non_loss_data=False,
                num_microbatches=num_microbatches,
                forward_data_store=reports,
                cp_group_size=cp_size,
                is_last_stage=True,
            )
            torch.testing.assert_close(
                reports[-1]["video loss"][1],
                torch.tensor(float(batch.video_target[batch.video_loss_mask].numel())),
            )
            torch.testing.assert_close(
                reports[-1]["audio loss"][1], torch.tensor(float(batch.audio_target.numel()))
            )
            scheduled_loss.backward()
            for name, parameter in model.named_parameters():
                assert parameter.grad is not None, f"Missing local gradient for {name}"

            # Independent oracle: concatenate full DP samples before each modality mean.
            video_errors, audio_errors = [], []
            for sample_rank in range(dp_size):
                full_batch, full_outputs = _cp_batch_and_outputs(
                    reference, sample_rank, None, microbatch
                )
                video_errors.append(
                    (full_outputs[0] - full_batch.video_target)[full_batch.video_loss_mask]
                )
                audio_errors.append(full_outputs[1] - full_batch.audio_target)
            full_errors = (torch.cat(video_errors), torch.cat(audio_errors))
            expected = sum(error.square().mean() for error in full_errors)
            (expected / num_microbatches).backward()
            for name, error in zip(expected_pairs, full_errors):
                expected_pairs[name] += torch.tensor(
                    [error.detach().square().sum().item(), error.numel()]
                )

        for name, parameter in model.named_parameters():
            gradient = parameter.grad.clone()
            dist.all_reduce(gradient)
            gradient /= world_size  # MFSDPv2 averages over its dp_cp mesh.
            torch.testing.assert_close(
                gradient, reference.get_parameter(name).grad, msg=lambda msg: f"{name}: {msg}"
            )
        reduced = _reduce_microbatch_losses(
            reports, is_sft=False, sft_loss_log_mode="token-weighted", group=dist.group.WORLD
        )
        for name, pair in expected_pairs.items():
            torch.testing.assert_close(reduced[name], pair[0] / pair[1])
    finally:
        dist.destroy_process_group()


class TestMiniMaxH3Training(unittest.TestCase):
    def test_separate_modality_means_and_condition_mask(self):
        batch = small_batch(small_h3_config())
        video = torch.full_like(batch.video_target, 2.0, requires_grad=True)
        audio = torch.full_like(batch.audio_target, 3.0, requires_grad=True)
        with torch.no_grad():
            video[~batch.video_loss_mask] = 1000
        loss, report = dit_loss(batch, (video, audio))
        self.assertEqual(loss.item(), 13.0)
        self.assertEqual((report["video loss"][0] / report["video loss"][1]).item(), 4.0)
        self.assertEqual((report["audio loss"][0] / report["audio loss"][1]).item(), 9.0)
        loss.backward()
        self.assertEqual(video.grad[~batch.video_loss_mask].abs().sum().item(), 0.0)
        torch.testing.assert_close(video.grad[batch.video_loss_mask].sum(), torch.tensor(4.0))
        torch.testing.assert_close(audio.grad.sum(), torch.tensor(6.0))

    def test_two_rank_uneven_document_gradient_and_reporting(self):
        with tempfile.TemporaryDirectory(prefix="h3-loss-") as tmp:
            mp.spawn(_uneven_dp_worker, args=(Path(tmp, "rendezvous").as_uri(),), nprocs=2)

    def test_rejects_globally_missing_modality(self):
        batch = small_batch(small_h3_config())
        batch = replace(batch, audio_target=batch.audio_target[:0])
        outputs = (torch.zeros_like(batch.video_target), torch.zeros_like(batch.audio_target))
        with self.assertRaisesRegex(ValueError, "positive global counts"):
            dit_loss(batch, outputs)

    def test_cp_two_rank_accumulated_gradient_and_reporting(self):
        with tempfile.TemporaryDirectory(prefix="h3-loss-cp-") as tmp:
            mp.spawn(
                _context_parallel_loss_worker, args=(Path(tmp, "rendezvous").as_uri(), 1), nprocs=2
            )

    def test_dp_cp_four_rank_accumulated_gradient_and_reporting(self):
        with tempfile.TemporaryDirectory(prefix="h3-loss-dp-cp-") as tmp:
            mp.spawn(
                _context_parallel_loss_worker, args=(Path(tmp, "rendezvous").as_uri(), 2), nprocs=4
            )

    def test_cli_rejects_mock_or_missing_real_data(self):
        argv = _h3_cli_argv()
        with patch("sys.argv", argv):
            args = add_dit_args(_dit_cli_parser()).parse_args()
        args.mock_data = True
        with self.assertRaisesRegex(ValueError, "mock-data"):
            dit_data_config_from_args(args)
        args.mock_data = False
        for paths in (None, [], [""], ["one", "two"]):
            with self.subTest(paths=paths):
                args.data_path = paths
                with self.assertRaisesRegex(ValueError, "data-path"):
                    dit_data_config_from_args(args)

    def test_entrypoint_builds_independent_static_and_deferred_specs(self):
        # A non-H3 spec supplies its own position semantics without running its factory.
        layout = DiTDataLayout(
            video_tag=1,
            text_tag=3,
            audio_tag=5,
            rope_frame_rescale=1.0,
            rope_frames_per_latent=(1, 2),
            rope_spatial_scale=8.0,
            audio_rope_step=2.0,
            keyframe_timestep=0.9,
        )
        config = DiTConfig(
            num_refiner_layers=0,
            in_channels=4,
            audio_in_channels=2,
            patch_size=(1, 1, 1),
            text_dim=7,
            freq_dim=4,
            time_embed_hidden_dim=12,
            time_embed_dim=6,
            rope_dims=(2, 2, 2),
            modality_count=6,
            data_layout=layout,
            qk_norm_eps=1e-4,
            final_norm_eps=1e-3,
        )
        module = ModuleType("dit_independent_specs")
        factory_configs = []

        def model_factory(model_config):
            factory_configs.append(model_config)
            return ModuleSpec(
                module=_IndependentDiTModel,
                params={
                    "scale": model_config.dit.in_channels + model_config.transformer.num_layers
                },
            )

        def config_factory(args, transformer):
            return replace(
                config,
                qk_norm_eps=transformer.layernorm_epsilon,
                final_norm_eps=transformer.layernorm_epsilon,
            )

        model_factory.metainfo = {"config_factory": config_factory}
        module.model_factory = model_factory
        module.static_spec = ModuleSpec(
            module=_IndependentDiTModel,
            params={"scale": 2.5},
            metainfo={"config_factory": config_factory},
        )
        for name, expected_scale in (("model_factory", 7.0), ("static_spec", 2.5)):
            with self.subTest(spec=name):
                factory_configs.clear()
                runtime = replace(
                    transformer_config(
                        num_layers=3,
                        hidden_size=16,
                        num_attention_heads=2,
                        kv_channels=8,
                        ffn_hidden_size=24,
                        layernorm_epsilon=1e-6,
                    ),
                    normalization="LayerNorm",
                    gated_linear_unit=False,
                    activation_func=torch.nn.functional.gelu,
                )
                argv = _dit_cli_argv(config, runtime, spec=(module.__name__, name), seq_length=28)
                with (
                    patch.dict("sys.modules", {module.__name__: module}),
                    patch("sys.argv", argv),
                    patch(
                        "megatron.training.argument_utils.core_transformer_config_from_args",
                        return_value=runtime,
                    ),
                ):
                    args = add_dit_args(_dit_cli_parser()).parse_args()
                    selected = dit_config_from_args(args)
                    data = dit_data_config_from_args(args)
                data.validate()
                self.assertEqual(factory_configs, [])
                self.assertEqual(
                    selected.dit,
                    replace(
                        config,
                        qk_norm_eps=runtime.layernorm_epsilon,
                        final_norm_eps=runtime.layernorm_epsilon,
                    ),
                )
                self.assertIs(selected.model_spec, getattr(module, name))
                self.assertEqual(args.normalization, "LayerNorm")
                self.assertFalse(args.swiglu)
                selected.finalize()
                self.assertEqual(factory_configs, [])
                model = selected.get_builder_cls()(selected).build_model(
                    pg_collection=sentinel.groups, pre_process=False, post_process=False
                )
                if name == "model_factory":
                    self.assertEqual(len(factory_configs), 1)
                    self.assertIs(factory_configs[0], selected)
                else:
                    self.assertEqual(factory_configs, [])
                self.assertIs(model.build_options["config"], selected.transformer)
                self.assertIs(model.build_options["pg_collection"], sentinel.groups)
                self.assertFalse(model.build_options["pre_process"])
                self.assertFalse(model.build_options["post_process"])
                inputs = torch.tensor([2.0, -3.0], requires_grad=True)
                output = model(inputs)
                torch.testing.assert_close(
                    output,
                    torch.tensor([2.0 * expected_scale, -3.0 * expected_scale]),
                    rtol=0,
                    atol=0,
                )
                output.sum().backward()
                torch.testing.assert_close(
                    inputs.grad, torch.full_like(inputs, expected_scale), rtol=0, atol=0
                )
                self.assertEqual(model.scale.grad.item(), -1.0)

        factory_configs.clear()
        argv = _dit_cli_argv(
            config, runtime, spec=(module.__name__, "model_factory"), seq_length=28
        )
        for metainfo in (None, {}, {"config_factory": sentinel.invalid_factory}):
            with (
                self.subTest(metainfo=metainfo),
                patch.object(model_factory, "metainfo", metainfo),
                patch.dict("sys.modules", {module.__name__: module}),
                patch("sys.argv", argv),
                patch(
                    "megatron.training.argument_utils.core_transformer_config_from_args",
                    return_value=runtime,
                ),
            ):
                args = add_dit_args(_dit_cli_parser()).parse_args()
                with self.assertRaisesRegex(ValueError, "config_factory"):
                    dit_config_from_args(args)
            self.assertEqual(factory_configs, [])

        with self.assertRaisesRegex(TypeError, "model_spec must be a ModuleSpec or a callable"):
            replace(selected, model_spec="dit_independent_specs.model_factory").validate()
        invalid_factory = replace(selected, model_spec=lambda _: None)
        invalid_factory.validate()
        with self.assertRaisesRegex(TypeError, "model_spec factory must return ModuleSpec"):
            invalid_factory.get_builder_cls()(invalid_factory).build_model(pg_collection=None)

    def test_cli_derives_time_width_and_uses_fixed_spec_layout(self):
        config = small_h3_config()
        runtime = transformer_config(layernorm_epsilon=2e-6)
        for explicit in (False, True):
            with self.subTest(explicit=explicit):
                argv = _dit_cli_argv(
                    config,
                    runtime,
                    spec=("megatron.core.models.dit.minimax_h3_spec", "get_minimax_h3_spec"),
                    seq_length=64,
                )
                if not explicit:
                    index = argv.index("--dit-time-embed-hidden-dim")
                    del argv[index : index + 2]
                with (
                    patch("sys.argv", argv),
                    patch(
                        "megatron.training.argument_utils.core_transformer_config_from_args",
                        return_value=runtime,
                    ),
                ):
                    args = add_dit_args(_dit_cli_parser()).parse_args()
                    selected = dit_config_from_args(args)
                self.assertEqual(
                    selected.dit.time_embed_hidden_dim,
                    config.time_embed_hidden_dim if explicit else runtime.hidden_size,
                )
                self.assertEqual(selected.dit.modality_count, 3)
                self.assertEqual(selected.dit.data_layout, config.data_layout)
                self.assertEqual(selected.dit.qk_norm_eps, runtime.layernorm_epsilon)
                self.assertEqual(selected.dit.final_norm_eps, runtime.layernorm_epsilon)

        zero_argv = argv + ["--dit-time-embed-hidden-dim", "0"]
        with (
            patch("sys.argv", zero_argv),
            patch(
                "megatron.training.argument_utils.core_transformer_config_from_args",
                return_value=runtime,
            ),
        ):
            args = add_dit_args(_dit_cli_parser()).parse_args()
            with self.assertRaisesRegex(
                ValueError, "time_embed_hidden_dim must be a positive integer"
            ):
                dit_config_from_args(args)

    def test_cli_noise_policy_controls_sampling_without_changing_data_source(self):
        parser = _dit_cli_parser()
        argv = _h3_cli_argv() + [
            "--dit-timestep-distribution",
            "logit-normal",
            "--dit-logit-mean",
            "-0.75",
            "--dit-logit-std",
            "1.25",
        ]
        with patch("sys.argv", argv):
            args = add_dit_args(parser).parse_args()
        training = dit_training_config_from_args(args)
        policy = training.noise
        data = dit_data_config_from_args(args)
        actual = sample_noise_level(policy, generator=torch.Generator().manual_seed(71))
        z = torch.randn((), generator=torch.Generator().manual_seed(71)).double()
        self.assertEqual(actual, torch.sigmoid(-0.75 + 1.25 * z).item())
        self.assertEqual((policy.video_shift, policy.audio_shift), (12.0, 3.0))
        self.assertEqual(data.path, "unused-cache-root")
        self.assertNotIn("video_shift", data.__dataclass_fields__)
        self.assertNotIn("audio_shift", data.__dataclass_fields__)

    def test_add_dit_args_registers_without_reading_process_arguments(self):
        parser = _dit_cli_parser()
        with (
            patch(
                "sys.argv",
                ["pretrain_dit.py", "--yaml-cfg", "does-not-exist.yaml", "--use-checkpoint-args"],
            ),
            patch.object(parser, "parse_args", side_effect=AssertionError("registration parsed")),
            patch(
                "argparse.ArgumentParser.parse_known_args",
                side_effect=AssertionError("registration preparsed"),
            ),
        ):
            self.assertIs(add_dit_args(parser), parser)

    def test_dit_parse_hook_preserves_yaml_result_and_rejects_checkpoint_arguments(self):
        parser = _dit_cli_parser()
        for use_checkpoint_args in (False, True):
            with self.subTest(use_checkpoint_args=use_checkpoint_args):
                args = SimpleNamespace(use_checkpoint_args=use_checkpoint_args)
                with patch("pretrain_dit.parse_yaml_args", return_value=args) as parse:
                    if use_checkpoint_args:
                        with self.assertRaisesRegex(ValueError, "--use-checkpoint-args"):
                            _parse_dit_args(parser, ignore_unknown_args=True)
                    else:
                        self.assertIs(_parse_dit_args(parser, ignore_unknown_args=True), args)
                parse.assert_called_once_with(parser, ignore_unknown_args=True)

    def test_get_batch_prepares_full_samples_before_cp_and_device_transfer(self):
        config = SimpleNamespace(
            model=SimpleNamespace(
                dit=sentinel.dit,
                seq_length=12,
                transformer=SimpleNamespace(context_parallel_size=2),
            ),
            data=sentinel.data,
            train=SimpleNamespace(noise=sentinel.noise),
        )
        groups = SimpleNamespace(dp=sentinel.dp, cp=Mock(), dp_cp=sentinel.dp_cp)
        groups.cp.size.return_value = 2
        groups.cp.rank.return_value = 1
        batch = Mock(max_seqlen=12)
        shard = Mock()
        shard.to.return_value = sentinel.cuda_batch
        with (
            patch("pretrain_dit.get_run_config", return_value=config),
            patch.object(config.model, "prepare_batch", create=True, return_value=batch) as prepare,
            patch("pretrain_dit.shard_dit_batch", return_value=shard) as split,
            patch("torch.cuda.current_device", return_value=0),
        ):
            actual = get_batch(iter([[sentinel.sample]]), groups)
        prepare.assert_called_once_with([sentinel.sample], noise_config=sentinel.noise)
        split.assert_called_once_with(batch, 2, 1)
        shard.to.assert_called_once_with(torch.device("cuda", 0))
        self.assertIs(actual, sentinel.cuda_batch)
        # Over-capacity documents must fail before either CP or device transfer.
        batch.max_seqlen = 13
        with (
            patch("pretrain_dit.get_run_config", return_value=config),
            patch.object(config.model, "prepare_batch", create=True, return_value=batch),
            patch("pretrain_dit.shard_dit_batch") as split,
        ):
            with self.assertRaisesRegex(ValueError, "exceeds --seq-length 12"):
                get_batch(iter([[sentinel.sample]]), groups)
            split.assert_not_called()

    def test_forward_uses_native_batch_timer_and_straggler_regions(self):
        groups = SimpleNamespace(dp=sentinel.dp, dp_cp=sentinel.dp_cp)
        config = SimpleNamespace(
            model=SimpleNamespace(transformer=SimpleNamespace(context_parallel_size=2))
        )
        model = Mock(return_value=sentinel.outputs)
        timers = Mock()
        detector = MagicMock()
        with (
            patch("pretrain_dit.get_run_config", return_value=config),
            patch("pretrain_dit.get_timers", return_value=timers),
            patch("pretrain_dit.stimer", detector),
            patch("pretrain_dit.get_attr_wrapped_model", return_value=groups),
            patch("pretrain_dit.get_batch", return_value=sentinel.batch) as batch_builder,
        ):
            outputs, loss_callback = forward_step(sentinel.iterator, model)
        batch_builder.assert_called_once_with(sentinel.iterator, groups)
        timers.assert_any_call("batch-generator", log_level=2)
        timers.return_value.start.assert_called_once_with()
        timers.return_value.stop.assert_called_once_with()
        detector.assert_called_once_with(bdata=True)
        detector.return_value.__enter__.assert_called_once_with()
        detector.__enter__.assert_called_once_with()
        model.assert_called_once_with(sentinel.batch)
        self.assertIs(outputs, sentinel.outputs)
        self.assertEqual(loss_callback.args, (sentinel.batch, sentinel.dp))
        self.assertEqual(loss_callback.keywords, {"dp_cp_group": sentinel.dp_cp})

    def test_forward_accepts_an_independent_loss_callback(self):
        video = torch.tensor([2.0], requires_grad=True)
        audio = torch.tensor([-1.0], requires_grad=True)
        groups = SimpleNamespace(dp=sentinel.dp)
        config = SimpleNamespace(
            model=SimpleNamespace(transformer=SimpleNamespace(context_parallel_size=1))
        )

        def objective(batch, dp_group, outputs, *, dp_cp_group=None):
            self.assertIs(batch, sentinel.batch)
            self.assertIs(dp_group, sentinel.dp)
            self.assertIsNone(dp_cp_group)
            loss = (outputs[0] - 1).square().sum() + 2 * outputs[1].square().sum()
            return loss, {"custom loss": torch.stack((loss.detach(), loss.new_tensor(1.0)))}

        with (
            patch("pretrain_dit.get_run_config", return_value=config),
            patch("pretrain_dit.get_timers", return_value=Mock()),
            patch("pretrain_dit.stimer", MagicMock()),
            patch("pretrain_dit.get_attr_wrapped_model", return_value=groups),
            patch("pretrain_dit.get_batch", return_value=sentinel.batch),
        ):
            outputs, callback = forward_step(
                sentinel.iterator, Mock(return_value=(video, audio)), loss_func=objective
            )
        self.assertIs(callback.func, objective)
        loss, report = callback(outputs)
        self.assertEqual(loss.item(), 3.0)
        torch.testing.assert_close(report["custom loss"], torch.tensor([3.0, 1.0]))
        loss.backward()
        torch.testing.assert_close(video.grad, torch.tensor([2.0]))
        torch.testing.assert_close(audio.grad, torch.tensor([-4.0]))

    def test_main_uses_native_parser_and_restart_store(self):
        model = SimpleNamespace(seq_length=12)
        data = SimpleNamespace(name='ultra-video', path='unused-cache-root', validate=Mock())
        run = SimpleNamespace(data=data, train=sentinel.training)
        train = Mock()
        parsed = Mock()
        objective = Mock()
        with (
            patch("pretrain_dit.set_startup_timestamps"),
            patch("pretrain_dit.parse_and_validate_args", return_value=parsed) as parse,
            patch("pretrain_dit.dit_config_from_args", return_value=model),
            patch("pretrain_dit.dit_data_config_from_args", return_value=data),
            patch("pretrain_dit.dit_training_config_from_args", return_value=sentinel.training),
            patch("pretrain_dit.pretrain_cfg_container_from_args", return_value=run) as build_run,
            patch("pretrain_dit.set_run_config"),
            patch("pretrain_dit.print_rank_0"),
            patch("pretrain_dit.loss_func", objective),
            patch(
                "pretrain_dit.inprocess_restart.maybe_wrap_for_inprocess_restart",
                return_value=(train, sentinel.store),
            ) as wrap,
            patch("pretrain_dit.pretrain", sentinel.pretrain),
        ):
            main()
        parse.assert_called_once_with(
            extra_args_provider=add_dit_args, yaml_args_provider=_parse_dit_args
        )
        build_run.assert_called_once_with(parsed, model, data_cfg=data, train_cfg=sentinel.training)
        data.validate.assert_called_once_with()
        wrap.assert_called_once_with(sentinel.pretrain, args=parsed)
        train.assert_called_once()
        self.assertIs(train.call_args.args[0], run)
        forward_callback = train.call_args.args[3]
        self.assertIs(forward_callback.func, forward_step)
        self.assertEqual(forward_callback.keywords, {"loss_func": objective})
        self.assertIs(train.call_args.kwargs["store"], sentinel.store)
        self.assertFalse(train.call_args.kwargs["build_tokenizer"])

    def test_native_builder_forward_and_backward(self):
        c = small_h3_config()
        config = DiTModelConfig(
            transformer=transformer_config(), dit=c, model_spec=get_minimax_h3_spec, seq_length=13
        )
        config.finalize()
        builder = config.get_builder_cls()(config)
        with self.assertRaisesRegex(ValueError, "ddp_config is required"):
            builder.build_distributed_models(None, use_megatron_fsdp=True)
        model = builder.build_model(pg_collection=None)
        batch = small_batch(c)
        outputs = model(batch)
        loss, _ = dit_loss(batch, outputs)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(p.grad is not None for p in model.parameters()))

    def test_native_builder_explicit_cpu_placement(self):
        # Exercise the actual placement helper, including its new device keyword.
        with tempfile.TemporaryDirectory(prefix="h3-builder-") as folder:
            owns_default_group = not dist.is_initialized()
            if owns_default_group:
                dist.init_process_group(
                    "gloo", init_method=Path(folder, "rendezvous").as_uri(), rank=0, world_size=1
                )
            group = dist.new_group(
                ranks=[dist.get_rank()], backend="gloo", use_local_synchronization=True
            )
            try:
                groups = ProcessGroupCollection(
                    tp=group, pp=group, cp=group, dp=group, gtp_remat=group
                )
                c = small_h3_config()
                config = DiTModelConfig(
                    transformer=transformer_config(),
                    dit=c,
                    model_spec=get_minimax_h3_spec,
                    seq_length=13,
                )
                (model,) = config.get_builder_cls()(config).build_distributed_models(
                    pg_collection=groups, wrap_with_ddp=False, device="cpu"
                )
                self.assertTrue(all(p.device.type == "cpu" for p in model.parameters()))
                batch = small_batch(c)
                loss, _ = dit_loss(batch, model(batch))
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(all(p.grad is not None for p in model.parameters()))
            finally:
                dist.destroy_process_group(group)
                if owns_default_group:
                    dist.destroy_process_group()

    def test_native_loader_preserves_variable_length_h3_samples(self):
        from megatron.training.datasets import data_samplers

        def shorten_second_document(sample):
            if sample["_seed"] % 2:
                sample["prompt_embeds"] = sample["prompt_embeds"][:, :3]
                sample["text_token_tags"] = sample["text_token_tags"][:3]
                sample["video_latent"] = sample["video_latent"][:, :2]
                sample["audio_latent"] = sample["audio_latent"][:, :9]
            return sample

        c = small_h3_config()
        data = DiTDataConfig(
            path="unused-cache-root", dataloader=DataloaderConfig(num_workers=0, pin_memory=False)
        )
        geometry = SimpleNamespace(frames=22, height=64, width=64, text_tokens=6)
        noise = DiTNoiseConfig(video_shift=12.0, audio_shift=3.0)
        data.validate()
        data.finalize()
        for split in (Split.train, Split.valid):
            # Exercise the shared loader contract independently of the train-only reader.
            dataset = SequenceWrapper(
                [shorten_second_document(make_dit_sample(i, c, geometry, seed=8)) for i in range(2)]
            )
            dataset.split = split
            for micro_batch_size in (1, 2):
                with self.subTest(split=split, micro_batch_size=micro_batch_size):
                    cfg = SimpleNamespace(
                        data=data,
                        model=DiTModelConfig(
                            transformer=transformer_config(),
                            dit=c,
                            model_spec=get_minimax_h3_spec,
                            seq_length=13,
                        ),
                        train=DiTTrainingConfig(micro_batch_size=micro_batch_size, noise=noise),
                        validation=SimpleNamespace(
                            eval_micro_batch_size=micro_batch_size, full_validation=False
                        ),
                    )
                    with (
                        patch.object(data_samplers, "get_run_config", return_value=cfg),
                        patch.object(data_samplers.mpu, "get_data_parallel_rank", return_value=0),
                        patch.object(
                            data_samplers.mpu, "get_data_parallel_world_size", return_value=1
                        ),
                    ):
                        loader = data_samplers.build_pretraining_data_loader(dataset, 0)
                        samples = next(iter(loader))
                        self.assertIsInstance(
                            loader.batch_sampler, data_samplers.MegatronPretrainingSampler
                        )
                        if micro_batch_size == 1:
                            resumed_loader = data_samplers.build_pretraining_data_loader(dataset, 1)
                            resumed = prepare_dit_batch(
                                next(iter(resumed_loader)), c, noise_config=noise
                            )
                            self.assertEqual(resumed.token_counts, ((3, 8, 18),))
                            torch.testing.assert_close(
                                resumed.hidden_states,
                                prepare_dit_batch(
                                    [dataset[1]], c, noise_config=noise
                                ).hidden_states,
                                rtol=0,
                                atol=0,
                            )
                    self.assertIsInstance(samples, list)
                    self.assertEqual(len(samples), micro_batch_size)
                    batch = prepare_dit_batch(samples, c, noise_config=noise)
                    self.assertEqual(
                        batch.token_counts, ((6, 28, 74), (3, 8, 18))[:micro_batch_size]
                    )
                    self.assertEqual(batch.hidden_states.dtype, torch.float32)
                    self.assertEqual(batch.encoder_hidden_states.shape[-1], c.text_dim)

    def test_h3_data_provider_serialization_and_validation(self):
        data = DiTDataConfig(
            path="unused-cache-root", dataloader=DataloaderConfig(num_workers=0, pin_memory=False)
        )
        serialized = data.to_cfg_dict()
        self.assertEqual(serialized["_target_"], "megatron.training.config.dit.DiTDataConfig")
        self.assertIsNone(serialized["dataset"])
        self.assertIsNone(serialized["dataset_type"])
        self.assertEqual(serialized["path"], "unused-cache-root")
        self.assertEqual(serialized["dataloader"]["num_workers"], 0)
        self.assertFalse(serialized["dataloader"]["pin_memory"])
        self.assertTrue(data.yields_unpacked_samples())
        with self.assertRaisesRegex(ValueError, "native single dataloader"):
            replace(data, dataloader=DataloaderConfig(dataloader_type="cyclic"))

    def test_provider_rejects_full_validation_before_building_datasets(self):
        cfg = SimpleNamespace(validation=SimpleNamespace(full_validation=True))
        with patch("megatron.training.global_vars.get_run_config", return_value=cfg):
            with self.assertRaisesRegex(ValueError, "does not support full validation"):
                train_valid_test_datasets_provider((4, 2, 0))
            cfg.validation.full_validation = False
            with self.assertRaisesRegex(ValueError, "does not support full validation"):
                train_valid_test_datasets_provider((4, None, 0))

    def test_memory_report_accepts_non_vocabulary_h3_model(self):
        c = small_h3_config()
        config = DiTModelConfig(
            transformer=transformer_config(), dit=c, model_spec=get_minimax_h3_spec, seq_length=13
        )
        output = io.StringIO()
        with redirect_stdout(output):
            estimate = report_theoretical_memory(
                SimpleNamespace(model=config),
                sequence_length=13,
                micro_batch_size=1,
                data_parallel_size=64,
                world_size=64,
            )
        self.assertIsNone(estimate)
        self.assertIn("DiT", output.getvalue())
        self.assertIn("measured CUDA memory", output.getvalue())

    def test_serialized_native_config_builds_model(self):
        try:
            import omegaconf  # noqa: F401
        except ImportError:
            self.skipTest("Native callable config deserialization requires OmegaConf")
        from megatron.training.config.instantiate_utils import instantiate

        data = DiTDataConfig(
            path="unused-cache-root", dataloader=DataloaderConfig(num_workers=0, pin_memory=False)
        )
        restored_data = instantiate(data.to_cfg_dict())
        self.assertIs(type(restored_data), DiTDataConfig)
        self.assertEqual(restored_data, data)
        restored_data.validate()
        self.assertTrue(restored_data.yields_unpacked_samples())
        training = DiTTrainingConfig(
            train_iters=3,
            micro_batch_size=1,
            global_batch_size=1,
            noise=DiTNoiseConfig(
                timestep_distribution="logit-normal",
                logit_mean=-0.4,
                logit_std=1.7,
                video_shift=12.0,
                audio_shift=3.0,
            ),
        )
        # Direct library callers may still reserve unused modality slots.
        c = replace(small_h3_config(), modality_count=7)
        runtime = transformer_config()
        for model_spec in (get_minimax_h3_spec, get_minimax_h3_model_spec(runtime, c)):
            with self.subTest(spec_type=type(model_spec).__name__):
                config = DiTModelConfig(
                    transformer=runtime, dit=c, model_spec=model_spec, seq_length=110
                )
                restored_model = ModelConfig.from_dict(config.as_dict())
                self.assertIsInstance(restored_model, DiTModelConfig)
                run = PretrainConfigContainer(
                    train=training,
                    model=config,
                    data=data,
                    optimizer=OptimizerConfig(),
                    scheduler=SchedulerConfig(),
                    logger=LoggerConfig(),
                    checkpoint=CheckpointConfig(),
                )
                serialized = run.to_dict()
                self.assertNotIn("data", serialized["model"])
                self.assertNotIn("noise", serialized["model"])
                restored = PretrainConfigContainer.from_dict(serialized)
                self.assertIs(type(restored.data), DiTDataConfig)
                self.assertEqual(restored.data, data)
                self.assertIs(type(restored.train), DiTTrainingConfig)
                self.assertIsInstance(restored.train.noise, DiTNoiseConfig)
                self.assertEqual(restored.train.noise, training.noise)
                self.assertEqual(restored.train.train_iters, training.train_iters)
                restored.data.validate()
                for rebuilt in (restored_model, restored.model):
                    if isinstance(model_spec, ModuleSpec):
                        self.assertIsInstance(rebuilt.model_spec, ModuleSpec)
                        self.assertIs(rebuilt.model_spec.module, model_spec.module)
                    else:
                        self.assertIs(rebuilt.model_spec, model_spec)
                    self.assertIsInstance(rebuilt.dit.patch_size, tuple)
                    self.assertIsInstance(rebuilt.dit.rope_dims, tuple)
                    self.assertIsInstance(rebuilt.dit.data_layout.rope_frames_per_latent, tuple)
                    self.assertEqual(rebuilt.dit, c)
                expected_generator = torch.Generator().manual_seed(81)
                actual_generator = torch.Generator().manual_seed(81)
                self.assertEqual(
                    [
                        sample_noise_level(restored.train.noise, generator=actual_generator)
                        for _ in range(3)
                    ],
                    [
                        sample_noise_level(training.noise, generator=expected_generator)
                        for _ in range(3)
                    ],
                )
                restored.model.finalize()
                model = restored.model.get_builder_cls()(restored.model).build_model(
                    pg_collection=None
                )
                outputs = model(small_batch(c))
                self.assertTrue(all(torch.isfinite(output).all() for output in outputs))


if __name__ == "__main__":
    unittest.main()
