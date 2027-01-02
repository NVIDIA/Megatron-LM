# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import signal
import sys
import types
from argparse import ArgumentError, ArgumentParser, Namespace
from contextlib import nullcontext
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Callable, Literal, Optional, Union
from unittest.mock import MagicMock, patch

import pytest
import torch

from megatron.core.distributed.distributed_data_parallel_config import DistributedDataParallelConfig
from megatron.core.optimizer import OptimizerConfig
from megatron.core.transformer import TransformerConfig, WideResidualConfig
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.training.argument_utils import (
    ArgumentGroupFactory,
    TypeInferenceError,
    _default_config_from_args,
    core_transformer_config_from_args,
    gpt_data_config_from_args,
    hybrid_config_from_args,
    model_config_from_args,
    pretrain_cfg_container_from_args,
)
from megatron.training.arguments import add_megatron_arguments, parse_args, validate_args
from megatron.training.config import CheckpointConfig, PretrainConfigContainer
from megatron.training.models import BertModelConfig, HybridModelConfig
from megatron.training.models.deepseek_v4 import normalize_dsv4_hybrid_csa_compress_ratios
from megatron.training.yaml_arguments import (
    core_config_from_args,
    core_transformer_config_from_yaml,
)


@dataclass
class DummyConfig:
    """A dummy configuration for testing."""

    name: str = "default_name"
    """Name of the configuration"""

    count: int = 42
    """Number of items"""

    learning_rate: float = 0.001
    """Learning rate for training"""

    enabled: bool = False
    """Whether feature is enabled"""

    disabled_feature: bool = True
    """Feature that is disabled by default"""

    enum_setting: signal.Signals = signal.SIGTERM
    """Setting with enum type to test enum handling"""


@dataclass(init=False)
class CapturingTransformerConfig:
    """Minimal config that records kwargs produced by core_transformer_config_from_args."""

    moe_use_norm_before_up_proj: bool = False
    hash_moe_vocab_size: int | None = None
    wide_residual: object = None

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


@pytest.mark.parametrize(
    "flag", [None, "--no-save-tokenizer-assets", "--disable-save-tokenizer-assets"]
)
def test_tokenizer_checkpoint_assets_flag_populates_args_and_config(flag):
    parser = ArgumentParser()
    add_megatron_arguments(parser)
    args = parser.parse_args([] if flag is None else [flag])
    assert args.save_tokenizer_assets is (flag is None)
    assert _default_config_from_args(CheckpointConfig, args).save_tokenizer_assets is (flag is None)


@pytest.mark.parametrize("enabled", [False, True])
def test_muon_syrk_cli_flag_reaches_optimizer_config_kwargs(enabled):
    parser = ArgumentParser()
    add_megatron_arguments(parser)
    args = parser.parse_args(["--muon-use-syrk"] if enabled else [])

    assert args.muon_use_syrk is enabled
    # Validate the config mapping before validate_args converts unrelated dtype flags.
    config_kwargs = _default_config_from_args(OptimizerConfig, args, return_instance=False)
    assert config_kwargs["muon_use_syrk"] is enabled


@pytest.mark.parametrize("count", [2, 3])
def test_fsdp_buffer_count_cli_reaches_ddp_config(count):
    parser = add_megatron_arguments(ArgumentParser())
    args = parser.parse_args(["--fsdp-double-buffer", "--fsdp-buffer-count", str(count)])
    kwargs = _default_config_from_args(DistributedDataParallelConfig, args, return_instance=False)
    assert kwargs["fsdp_buffer_count"] == count
    assert kwargs["fsdp_double_buffer"] is True


def _minimal_training_args(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['test_argument_utils.py', '--freeze-base-model-for-mtp'])
    args = parse_args()
    args.num_layers = 2
    args.hidden_size = 128
    args.num_attention_heads = 4
    args.max_position_embeddings = 1024
    args.seq_length = 1024
    args.micro_batch_size = 1
    args.train_iters = 1
    args.lr = 1e-4
    args.tokenizer_type = 'NullTokenizer'
    args.vocab_size = 1024
    return args


def test_sft_context_parallel_checks_pack_width_not_truncation_limit(monkeypatch):
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "1")
    args = _minimal_training_args(monkeypatch)
    args.freeze_base_model_for_mtp = False
    args.sft = True
    args.seq_length = 33
    args.max_seq_length_per_sample = 64
    args.context_parallel_size = 2
    args.world_size = 2
    args.bf16 = True
    args.create_attention_mask_in_dataloader = False
    validate_args(args)
    cfg = pretrain_cfg_container_from_args(args, data_cfg=gpt_data_config_from_args(args))
    cfg.validate()
    assert cfg.data.dataset.sequence_length == 33
    assert cfg.model.transformer.max_seq_length_per_sample == 64


@pytest.mark.parametrize("is_hybrid", [False, True], ids=["uniform", "hybrid-config-list"])
def test_uneven_pipeline_split_requires_hybrid_model(monkeypatch, is_hybrid):
    args = _minimal_training_args(monkeypatch)
    args.world_size = 2
    args.rank = 0
    args.pipeline_model_parallel_size = 2
    args.num_layers = 3
    args.is_hybrid_model = is_hybrid

    with nullcontext() if is_hybrid else pytest.raises(AssertionError, match="divisible by"):
        validate_args(args)

    if is_hybrid:
        assert isinstance(model_config_from_args(args), HybridModelConfig)


def test_hybrid_cli_rejects_inferring_virtual_stages_from_layer_count(monkeypatch):
    args = _minimal_training_args(monkeypatch)
    args.is_hybrid_model = True
    args.num_layers_per_virtual_pipeline_stage = 1
    with pytest.raises(ValueError, match="--num-virtual-stages-per-pipeline-rank"):
        validate_args(args)


@pytest.mark.parametrize("version", [1, 2])
def test_megatron_fsdp_user_buffer_registration_matches_version(monkeypatch, version):
    monkeypatch.delenv("CUDA_DEVICE_MAX_CONNECTIONS", raising=False)
    args = _minimal_training_args(monkeypatch)
    args.use_megatron_fsdp = True
    args.megatron_fsdp_version = version
    args.nccl_ub = True
    args.ckpt_format = "fsdp_dtensor"
    args = validate_args(args)
    assert args.fsdp_manual_registration is (version == 1)
    assert not args.fsdp_double_buffer


def test_moe_norm_flag_reaches_transformer_config():
    """The generated LatentMoE norm flag should populate the model config."""
    parser = ArgumentParser()
    add_megatron_arguments(parser)

    default_args = parser.parse_args([])
    assert default_args.moe_use_norm_before_up_proj is False

    enabled_args = parser.parse_args(["--moe-use-norm-before-up-proj"])
    # params_dtype has no CLI flag of its own; validate_args normally derives it.
    enabled_args.params_dtype = torch.float32
    config = core_transformer_config_from_args(
        enabled_args, config_class=CapturingTransformerConfig
    )

    assert config.moe_use_norm_before_up_proj is True


@pytest.mark.parametrize("name", ["gtp_remat_nccl_ub", "gtp_expert_remat_nccl_ub"])
def test_gtp_userbuffer_flags_preserve_cli_contract(name):
    parser = ArgumentParser()
    add_megatron_arguments(parser)
    flag = "--" + name.replace("_", "-")
    assert getattr(parser.parse_args([]), name) is None
    # A bare flag parses to []; validate_args expands it to both collectives.
    assert getattr(parser.parse_args([flag]), name) == []
    assert getattr(parser.parse_args([flag, "rs"]), name) == ["rs"]
    with pytest.raises(SystemExit):
        parser.parse_args([flag, "foo"])


def test_moe_backend_arguments():
    parser = ArgumentParser()
    add_megatron_arguments(parser)
    args = parser.parse_args([])
    assert args.moe_token_dispatcher_type == "alltoall"
    assert args.moe_grouped_gemm is True
    assert parser.parse_args(["--moe-grouped-gemm"]).moe_grouped_gemm is True
    assert parser.parse_args(["--no-moe-grouped-gemm"]).moe_grouped_gemm is False


def test_no_megatron_fsdp_padded_shards_flag_reaches_ddp_config():
    """--no-megatron-fsdp-padded-shards should disable padded shards in the DDP config."""
    from megatron.training.argument_utils import get_megatron_ddp_config

    parser = ArgumentParser()
    add_megatron_arguments(parser)

    default_args = parser.parse_args([])
    assert default_args.megatron_fsdp_padded_shards is True
    assert get_megatron_ddp_config(default_args, use_torch_fsdp2=False).megatron_fsdp_padded_shards

    disabled_args = parser.parse_args(["--no-megatron-fsdp-padded-shards"])
    assert disabled_args.megatron_fsdp_padded_shards is False
    ddp_config = get_megatron_ddp_config(disabled_args, use_torch_fsdp2=False)
    assert ddp_config.megatron_fsdp_padded_shards is False


@pytest.mark.parametrize('explicit_hash_vocab_size', [None, 100007])
def test_hash_moe_vocab_is_initialized_before_config_conversion(
    monkeypatch, explicit_hash_vocab_size
):
    from megatron.training import global_vars, vocab_utils

    parser = ArgumentParser()
    add_megatron_arguments(parser)
    args = parser.parse_args([])
    args.params_dtype = torch.float32
    args.moe_num_hash_layers = 1
    args.hash_moe_vocab_size = explicit_hash_vocab_size
    args.vocab_size = 100000
    tokenizer = SimpleNamespace(vocab_size=100003)
    cfg = MagicMock()
    cfg.tokenizer = SimpleNamespace(pad_vocab_size=True, padded_vocab_size=100352)
    monkeypatch.setattr(global_vars, '_GLOBAL_TOKENIZER', None)
    monkeypatch.setattr(vocab_utils, 'build_tokenizer', lambda _args: tokenizer)

    global_vars._build_tokenizer(cfg, args)
    config = core_transformer_config_from_args(args, config_class=CapturingTransformerConfig)

    expected = 100003 if explicit_hash_vocab_size is None else explicit_hash_vocab_size
    assert config.hash_moe_vocab_size == expected
    assert args.hash_moe_vocab_size == expected
    assert args.vocab_size == 100000
    assert cfg.tokenizer.padded_vocab_size == 100352


@pytest.mark.parametrize('legacy', [False, True])
@pytest.mark.parametrize('explicit_size', [None, 100007])
@pytest.mark.parametrize('declared_vocab_size', [None, 100000])
def test_hash_config_resolves_vocabulary_before_runtime_services(
    monkeypatch, legacy, explicit_size, declared_vocab_size
):
    from megatron.training import argument_utils, global_vars

    args = add_megatron_arguments(ArgumentParser()).parse_args([])
    args.params_dtype = torch.float32
    args.moe_n_hash_layers = int(legacy)
    args.moe_num_hash_layers = int(not legacy)
    args.hash_moe_vocab_size = explicit_size
    args.vocab_size = declared_vocab_size
    args.tokenizer_type = 'HuggingFaceTokenizer'
    args.padded_vocab_size = None
    initialized_tokenizer = global_vars._GLOBAL_TOKENIZER

    def probe(received_args):
        assert received_args is args
        args.padded_vocab_size = 100352
        return SimpleNamespace(vocab_size=100003)

    tokenizer_factory = MagicMock(side_effect=probe)
    monkeypatch.setattr(argument_utils, 'build_tokenizer', tokenizer_factory)
    config = core_transformer_config_from_args(args, config_class=CapturingTransformerConfig)
    assert config.hash_moe_vocab_size == (
        explicit_size if explicit_size is not None else 100352 if legacy else 100003
    )
    assert tokenizer_factory.call_count == int(explicit_size is None)
    assert global_vars._GLOBAL_TOKENIZER is initialized_tokenizer


def test_legacy_hash_config_keeps_restored_padded_vocab_without_tokenizer(monkeypatch):
    args = add_megatron_arguments(ArgumentParser()).parse_args([])
    args.params_dtype = torch.float32
    args.moe_n_hash_layers = 1
    args.padded_vocab_size = 100352
    with patch('megatron.training.argument_utils.build_tokenizer') as tokenizer_factory:
        config = core_transformer_config_from_args(args, config_class=CapturingTransformerConfig)
    tokenizer_factory.assert_not_called()
    assert config.hash_moe_vocab_size == 100352


# ---------------------------------------------------------------------------
# Tests for the Megatron-FSDP v2 pipeline-output dealloc opt-out
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fsdp_kwargs, expected",
    [
        ({}, True),
        ({"use_megatron_fsdp": True, "megatron_fsdp_version": 1}, True),
        ({"use_megatron_fsdp": True, "megatron_fsdp_version": 2}, False),
    ],
)
def test_deallocate_pipeline_outputs_follows_mfsdp_version(fsdp_kwargs, expected):
    """The Python-args path keeps the pseudo-free on except for Megatron-FSDP v2."""
    parser = ArgumentParser()
    add_megatron_arguments(parser)
    args = parser.parse_args([])
    # params_dtype has no CLI flag of its own; validate_args normally derives it.
    args.params_dtype = torch.float32
    for name, value in fsdp_kwargs.items():
        setattr(args, name, value)

    config = core_transformer_config_from_args(args, config_class=CapturingTransformerConfig)

    assert config.deallocate_pipeline_outputs is expected


@pytest.mark.parametrize(
    "fsdp_kwargs, expected",
    [
        ({}, True),
        ({"use_megatron_fsdp": True, "megatron_fsdp_version": 1}, True),
        ({"use_megatron_fsdp": True, "megatron_fsdp_version": 2}, False),
    ],
)
@pytest.mark.parametrize("execution_bound", [None, 128])
def test_yaml_deallocate_pipeline_outputs_follows_mfsdp_version(
    fsdp_kwargs, expected, execution_bound
):
    """The YAML path reads the FSDP flags from the outer namespace before rebinding."""
    language_model = Namespace(
        **vars(TransformerConfig(num_layers=2, hidden_size=64, num_attention_heads=4))
    )
    language_model.params_dtype = torch.float32
    language_model.activation_func = "gelu"
    language_model.embedding_init_method = "xavier_uniform"
    language_model.max_seq_length_per_sample = execution_bound

    # ``core_transformer_config_from_yaml`` merges the ``language_model`` and
    # ``model_parallel`` sections, and this fixture already carries every
    # TransformerConfig field in ``language_model``; repeating one here raises
    # ``TypeError: got multiple values for keyword argument``.
    args = SimpleNamespace(
        language_model=language_model, model_parallel=SimpleNamespace(), **fsdp_kwargs
    )

    config = core_transformer_config_from_yaml(args)

    assert config.deallocate_pipeline_outputs is expected
    assert config.max_seq_length_per_sample == execution_bound


def test_yaml_config_defaults_missing_dsa_indexer_topk_tie_break_to_none():
    """Pre-existing YAML configs omitting dsa_indexer_topk_tie_break load with None."""
    language_model = Namespace(
        **vars(TransformerConfig(num_layers=2, hidden_size=64, num_attention_heads=4))
    )
    delattr(language_model, "dsa_indexer_topk_tie_break")
    language_model.params_dtype = torch.float32
    language_model.activation_func = "gelu"
    language_model.embedding_init_method = "xavier_uniform"
    args = SimpleNamespace(language_model=language_model, model_parallel=SimpleNamespace())

    config = core_transformer_config_from_yaml(args)
    assert config.dsa_indexer_topk_tie_break is None

    explicit_ns = Namespace(**vars(language_model), dsa_indexer_topk_tie_break="large")
    assert core_config_from_args(explicit_ns, TransformerConfig)["dsa_indexer_topk_tie_break"] == (
        "large"
    )

    missing_other = Namespace(**vars(language_model))
    delattr(missing_other, "dsa_indexer_topk_freq")
    with pytest.raises(Exception, match="Missing argument dsa_indexer_topk_freq"):
        core_transformer_config_from_yaml(
            SimpleNamespace(language_model=missing_other, model_parallel=SimpleNamespace())
        )


def test_wide_residual_cli_builds_typed_config():
    """Flat training arguments should build the nested core configuration."""
    parser = ArgumentParser()
    add_megatron_arguments(parser)

    disabled_args = parser.parse_args([])
    disabled_args.params_dtype = torch.float32
    disabled_config = core_transformer_config_from_args(
        disabled_args, config_class=CapturingTransformerConfig
    )
    assert disabled_config.wide_residual is None

    enabled_args = parser.parse_args(
        [
            '--wide-residual',
            '3',
            '--wide-residual-streamwise-sigmoid-init-scale',
            '0.02',
            '--wide-residual-learned-retention',
            '--wide-residual-retention-init',
            '0.998',
            '--wide-residual-retention-max-forget',
            '0.2',
        ]
    )
    enabled_args.params_dtype = torch.float32
    enabled_config = core_transformer_config_from_args(
        enabled_args, config_class=CapturingTransformerConfig
    )

    assert isinstance(enabled_config.wide_residual, WideResidualConfig)
    assert enabled_config.wide_residual.num_streams == 3
    assert enabled_config.wide_residual.streamwise_sigmoid_init_scale == 0.02
    assert enabled_config.wide_residual.learned_retention
    assert enabled_config.wide_residual.retention_init == 0.998
    assert enabled_config.wide_residual.retention_max_forget == 0.2


@pytest.mark.parametrize(
    'option',
    [
        ['--wide-residual-streamwise-sigmoid-init-scale', '0.02'],
        ['--wide-residual-learned-retention'],
        ['--wide-residual-retention-init', '0.998'],
        ['--wide-residual-retention-max-forget', '0.2'],
    ],
)
def test_wide_residual_controls_require_wide_residual(option):
    """Dependent controls must not be silently ignored when wide residuals are disabled."""
    parser = ArgumentParser()
    add_megatron_arguments(parser)
    args = parser.parse_args(option)
    args.params_dtype = torch.float32

    with pytest.raises(ValueError, match='require --wide-residual'):
        core_transformer_config_from_args(args, config_class=CapturingTransformerConfig)


def test_wide_residual_cli_rejects_yaml_config(monkeypatch):
    """The experimental YAML path must not silently discard wide-residual CLI controls."""
    monkeypatch.setattr(
        sys, 'argv', ['test_argument_utils.py', '--yaml-cfg', 'unused.yaml', '--wide-residual', '3']
    )

    with pytest.raises(ValueError, match='cannot be combined with --yaml-cfg'):
        parse_args()


def test_moe_norm_flag_requires_latent_size(monkeypatch):
    """validate_args should reject the LatentMoE norm flag without a latent size."""
    monkeypatch.setattr(sys, 'argv', ['test_argument_utils.py'])
    args = parse_args()
    args.num_layers = 2
    args.hidden_size = 128
    args.num_attention_heads = 4
    args.max_position_embeddings = 1024
    args.seq_length = 1024
    args.micro_batch_size = 1
    # Let validate_args derive a global batch size that is valid for the
    # active data-parallel size in distributed unit-test jobs.
    args.train_iters = 1
    args.lr = 1e-4
    args.tokenizer_type = 'NullTokenizer'
    args.vocab_size = 1024
    args.moe_use_norm_before_up_proj = True
    args.moe_latent_size = None

    with pytest.raises(AssertionError, match="--moe-use-norm-before-up-proj requires"):
        validate_args(args)


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        (
            {"mtp_num_layers": 1, "freeze_all_layers": True, "position_embedding_type": "rope"},
            "cannot be combined with --freeze-all-layers",
        )
    ],
)
def test_freeze_base_model_for_mtp_validation(monkeypatch, overrides, error):
    args = _minimal_training_args(monkeypatch)
    for name, value in overrides.items():
        setattr(args, name, value)

    with pytest.raises(AssertionError, match=error):
        validate_args(args)


@pytest.mark.parametrize("fsdp_flag", ["use_torch_fsdp2", "use_megatron_fsdp"])
def test_shortcut_connection_rejects_fsdp(monkeypatch, fsdp_flag):
    """validate_args should reject FSDP, whose per-layer param gather the block bypasses."""
    monkeypatch.setattr(sys, 'argv', ['test_argument_utils.py'])
    args = parse_args()
    args.num_layers = 2
    args.hidden_size = 128
    args.num_attention_heads = 4
    args.max_position_embeddings = 1024
    args.seq_length = 1024
    args.micro_batch_size = 1
    args.train_iters = 1
    args.lr = 1e-4
    args.tokenizer_type = 'NullTokenizer'
    args.vocab_size = 1024
    args.moe_shortcut_connection = True
    setattr(args, fsdp_flag, True)

    with pytest.raises(AssertionError, match="FSDP is not supported"):
        validate_args(args)


@dataclass
class ConfigWithOptional:
    """Config with optional fields."""

    required_field: str = "required"
    """A required field"""

    optional_field: Optional[int] = None
    """An optional integer field"""

    optional_str: Optional[str] = "default"
    """An optional string with default"""

    int_new_form: int | None = None
    """Optional using new syntax"""

    str_new_form: str | None = "default"
    """Optional string using new syntax"""


@dataclass
class ConfigWithList:
    """Config with list fields."""

    tags: list[str] = field(default_factory=list)
    """List of tags"""

    numbers: list[int] = field(default_factory=lambda: [1, 2, 3])
    """List of numbers with default"""


@dataclass
class ConfigWithLiteral:
    """Config with Literal types."""

    mode: Literal["train", "eval", "test"] = "train"
    """Operating mode"""

    precision: Literal[16, 32] = 32
    """Precision level"""


class TestDsv4HybridCsaCompressRatioNormalization:
    """Test the DSv4 HybridModel compression-ratio migration contract."""

    @pytest.mark.parametrize(
        ("provided", "expected_config_ratios"),
        [
            (None, [0, 0, 0, 4, 128, 0]),
            ([0, 4, 128], [0, 0, 0, 4, 128, 0]),
            ([0, 0, 0, 4, 128, 0], [0, 0, 0, 4, 128, 0]),
        ],
    )
    def test_normalizes_default_compact_and_padded_ratios(self, provided, expected_config_ratios):
        args = Namespace(experimental_attention_variant='dsv4_hybrid', csa_compress_ratios=provided)
        config_kwargs = {}

        normalize_dsv4_hybrid_csa_compress_ratios(args, config_kwargs, "-W|EC/H-")

        assert args.csa_compress_ratios == expected_config_ratios
        assert config_kwargs['csa_compress_ratios'] == expected_config_ratios

    @pytest.mark.parametrize("provided", [None, [0, 4, 128], [0, 0, 4, 0, 128, 0]])
    def test_layer_group_brackets_are_not_layers(self, provided):
        """EP-overlap group brackets neither consume nor pad a ratio slot."""
        args = Namespace(experimental_attention_variant='dsv4_hybrid', csa_compress_ratios=provided)
        config_kwargs = {}

        normalize_dsv4_hybrid_csa_compress_ratios(args, config_kwargs, "[WE]|[CE]/H-")

        assert args.csa_compress_ratios == [0, 0, 4, 0, 128, 0]
        assert config_kwargs['csa_compress_ratios'] == [0, 0, 4, 0, 128, 0]

    def test_normalizes_repeated_mtp_patterns(self):
        args = Namespace(experimental_attention_variant='dsv4_hybrid', csa_compress_ratios=None)
        config_kwargs = {}

        normalize_dsv4_hybrid_csa_compress_ratios(args, config_kwargs, "W|C/H-/H-")

        assert args.csa_compress_ratios == [0, 4, 128, 0, 128, 0]
        assert config_kwargs['csa_compress_ratios'] == [0, 4, 128, 0, 128, 0]

    @pytest.mark.parametrize(
        ("provided", "message"),
        [
            ([0, 8, 128], "ratio 8.*symbol 'C'.*expected 4"),
            ([1, 0, 0, 4, 128, 0], "non-DSv4 hybrid symbol '-'.*non-zero ratio 1"),
            ([0, 4], r"length \(2\).*W/C/H attention symbols \(3\)"),
        ],
    )
    def test_rejects_invalid_ratios(self, provided, message):
        args = Namespace(experimental_attention_variant='dsv4_hybrid', csa_compress_ratios=provided)

        with pytest.raises(AssertionError, match=message):
            normalize_dsv4_hybrid_csa_compress_ratios(args, {}, "-W|EC/H-")

    def test_ordinary_d_does_not_consume_a_dsv4_ratio(self):
        args = Namespace(experimental_attention_variant='dsv4_hybrid', csa_compress_ratios=[4])
        config_kwargs = {}

        normalize_dsv4_hybrid_csa_compress_ratios(args, config_kwargs, "D-C/D")

        assert args.csa_compress_ratios == [0, 0, 4, 0]
        assert config_kwargs['csa_compress_ratios'] == [0, 0, 4, 0]


class TestHybridConfigFromArgs:
    """Test static and config-aware HybridStack spec resolution."""

    @staticmethod
    def _args():
        return Namespace(
            spec=["test_module", "test_spec"],
            fp16_lm_cross_entropy=False,
            hybrid_layer_pattern="M",
            position_embedding_type="none",
            rotary_percent=1.0,
            rotary_base=10000,
            make_vocab_size_divisible_by=128,
            rotary_seq_len_interpolation_factor=None,
            max_position_embeddings=1024,
            untie_embeddings_and_output_weights=False,
            padded_vocab_size=128,
        )

    @staticmethod
    def _transformer_config():
        return types.SimpleNamespace(
            transformer_impl="transformer_engine", inference_fuse_tp_communication=False
        )

    @patch("megatron.training.argument_utils.import_module")
    def test_preserves_static_module_spec(self, mock_import_module):
        static_spec = ModuleSpec(module=object)
        mock_import_module.return_value = static_spec

        config = hybrid_config_from_args(self._args(), config=self._transformer_config())

        assert config.hybrid_stack_spec is static_spec

    @patch("megatron.training.argument_utils.import_module")
    def test_resolves_config_aware_spec_factory(self, mock_import_module):
        resolved_spec = ModuleSpec(module=object)
        spec_factory = MagicMock(return_value=resolved_spec)
        mock_import_module.return_value = spec_factory
        transformer_config = self._transformer_config()

        config = hybrid_config_from_args(self._args(), config=transformer_config)

        spec_factory.assert_called_once_with(transformer_config)
        assert config.hybrid_stack_spec is resolved_spec

    @pytest.mark.parametrize("spec", [object(), lambda _config: object()])
    @patch("megatron.training.argument_utils.import_module")
    def test_rejects_invalid_spec_or_factory_result(self, mock_import_module, spec):
        mock_import_module.return_value = spec
        with pytest.raises(TypeError, match="ModuleSpec or a config-to-ModuleSpec factory"):
            hybrid_config_from_args(self._args(), config=self._transformer_config())

    def test_retained_dsv4_recipe_factory_builds_real_layer_specs(self):
        from megatron.core.transformer.experimental_attention_variant.deepseek_v4_hybrid_attention import (
            DSv4HybridSelfAttention,
        )
        from megatron.core.transformer.transformer_config import MLATransformerConfig

        args = self._args()
        args.spec = ["megatron.core.models.hybrid.hybrid_layer_specs", "hybrid_dsv4_stack_spec"]
        args.hybrid_layer_pattern = "DCHW"
        transformer = MLATransformerConfig(
            num_layers=4,
            hidden_size=128,
            num_attention_heads=4,
            is_hybrid_model=True,
            experimental_attention_variant="dsv4_hybrid",
            csa_compress_ratios=[4, 4, 128, 0],
        )
        config = hybrid_config_from_args(args, config=transformer)
        layers = config.hybrid_stack_spec.submodules
        for name, ratio in (
            ("dsa_layer", None),
            ("csa_layer", 4),
            ("hca_layer", 128),
            ("window_layer", 0),
        ):
            attention = getattr(layers, name).submodules.self_attention
            assert attention.module is DSv4HybridSelfAttention
            if ratio is not None:
                assert attention.params["compress_ratio"] == ratio


class TestArgumentGroupFactoryBasic:
    """Test basic functionality of ArgumentGroupFactory."""

    def test_creates_argument_group(self):
        """Test that build_group creates an argument group."""
        parser = ArgumentParser()
        factory = ArgumentGroupFactory(DummyConfig)

        arg_group = factory.build_group(parser, title="Test Group")

        assert arg_group is not None
        assert arg_group.title == "Test Group"
        assert arg_group.description == DummyConfig.__doc__

    def test_all_fields_added(self):
        """Test that all dataclass fields are added as arguments."""
        parser = ArgumentParser()
        factory = ArgumentGroupFactory(DummyConfig)

        factory.build_group(parser, title="Test Group")

        # Parse empty args to get all defaults
        args = parser.parse_args([])

        # Check all fields exist
        assert hasattr(args, 'name')
        assert hasattr(args, 'count')
        assert hasattr(args, 'learning_rate')
        assert hasattr(args, 'enabled')
        assert hasattr(args, 'disabled_feature')

    def test_default_values_preserved(self):
        """Test that default values from dataclass are preserved."""
        parser = ArgumentParser()
        factory = ArgumentGroupFactory(DummyConfig)

        factory.build_group(parser, title="Test Group")
        args = parser.parse_args([])

        assert args.name == "default_name"
        assert args.count == 42
        assert args.learning_rate == 0.001
        assert args.enabled == False
        assert args.disabled_feature == True

    def test_argument_types(self):
        """Test that argument types are correctly inferred."""
        parser = ArgumentParser()
        factory = ArgumentGroupFactory(DummyConfig)

        factory.build_group(parser, title="Test Group")

        # Parse with actual values
        args = parser.parse_args(
            ['--name', 'test_name', '--count', '100', '--learning-rate', '0.01']
        )

        assert isinstance(args.name, str)
        assert args.name == 'test_name'
        assert isinstance(args.count, int)
        assert args.count == 100
        assert isinstance(args.learning_rate, float)
        assert args.learning_rate == 0.01

    def test_boolean_store_true(self):
        """Test that boolean fields with default False use store_true."""
        parser = ArgumentParser()
        factory = ArgumentGroupFactory(DummyConfig)

        factory.build_group(parser, title="Test Group")

        # Without flag, should be False
        args = parser.parse_args([])
        assert args.enabled == False

        # With flag, should be True
        args = parser.parse_args(['--enabled'])
        assert args.enabled == True

    def test_boolean_store_false(self):
        """Test that boolean fields with default True use store_false with no- prefix."""
        parser = ArgumentParser()
        factory = ArgumentGroupFactory(DummyConfig)

        factory.build_group(parser, title="Test Group")

        # Without flag, should be True
        args = parser.parse_args([])
        assert args.disabled_feature == True

        # With --no- flag, should be False
        args = parser.parse_args(['--no-disabled-feature'])
        assert args.disabled_feature == False

        # With --disable- flag, should also be False
        args = parser.parse_args(['--disable-disabled-feature'])
        assert args.disabled_feature == False

    def test_field_docstrings_as_help(self):
        """Test that field docstrings are extracted and used as help text."""
        parser = ArgumentParser()
        factory = ArgumentGroupFactory(DummyConfig)

        # Check that field_docstrings were extracted
        assert 'name' in factory.field_docstrings
        assert factory.field_docstrings['name'] == "Name of the configuration"
        assert factory.field_docstrings['count'] == "Number of items"
        assert factory.field_docstrings['learning_rate'] == "Learning rate for training"

    def test_enum_handling(self):
        """Test that enum types are handled correctly."""
        parser = ArgumentParser(exit_on_error=False)
        factory = ArgumentGroupFactory(DummyConfig)

        factory.build_group(parser, title="Test Group")

        args = parser.parse_args([])
        assert args.enum_setting == signal.SIGTERM

        # test a different valid enum value
        args = parser.parse_args(["--enum-setting", "SIGINT"])
        assert args.enum_setting == signal.SIGINT

        # test an invalid enum value
        with pytest.raises(KeyError, match="sigbar"):
            parser.parse_args(["--enum-setting", "sigbar"])


class TestArgumentGroupFactoryExclusion:
    """Test exclusion functionality."""

    def test_exclude_single_field(self):
        """Test excluding a single field."""
        parser = ArgumentParser()
        factory = ArgumentGroupFactory(DummyConfig, exclude=['count'])

        factory.build_group(parser, title="Test Group")
        args = parser.parse_args([])

        # Excluded field should not exist
        assert hasattr(args, 'name')
        assert not hasattr(args, 'count')
        assert hasattr(args, 'learning_rate')

    def test_exclude_multiple_fields(self):
        """Test excluding multiple fields."""
        parser = ArgumentParser()
        factory = ArgumentGroupFactory(DummyConfig, exclude=['count', 'learning_rate'])

        factory.build_group(parser, title="Test Group")
        args = parser.parse_args([])

        assert hasattr(args, 'name')
        assert not hasattr(args, 'count')
        assert not hasattr(args, 'learning_rate')
        assert hasattr(args, 'enabled')


class TestArgumentGroupFactoryPrefix:
    """Test prefixed argument names."""

    def test_prefix_applies_to_names_and_destinations(self):
        """Test that every flag and destination carries the prefix."""
        parser = ArgumentParser()
        factory = ArgumentGroupFactory(DummyConfig, prefix="dummy")

        factory.build_group(parser, title="Test Group")
        args = parser.parse_args(
            ["--dummy-name", "custom", "--dummy-enabled", "--no-dummy-disabled-feature"]
        )

        assert args.dummy_name == "custom"
        assert args.dummy_enabled is True
        assert args.dummy_disabled_feature is False
        assert not hasattr(args, "name")
        with pytest.raises(SystemExit):
            parser.parse_args(["--name", "custom"])

    def test_default_config_from_args_reads_prefixed_arguments(self):
        """Test that the same prefix maps parsed arguments back onto the dataclass."""
        parser = ArgumentParser()
        ArgumentGroupFactory(DummyConfig, prefix="dummy").build_group(parser, title="Test Group")

        args = parser.parse_args(["--dummy-count", "7"])

        assert _default_config_from_args(DummyConfig, args, prefix="dummy") == DummyConfig(count=7)


class TestArgumentGroupFactoryOptional:
    """Test handling of Optional types."""

    def test_optional_fields(self):
        """Test that Optional fields are handled correctly."""
        parser = ArgumentParser()
        factory = ArgumentGroupFactory(ConfigWithOptional)

        factory.build_group(parser, title="Test Group")

        # Default values
        args = parser.parse_args([])
        assert args.required_field == "required"
        assert args.optional_field is None
        assert args.optional_str == "default"

        # Provided values
        args = parser.parse_args(
            ['--required-field', 'new_value', '--optional-field', '123', '--optional-str', 'custom']
        )
        assert args.required_field == "new_value"
        assert args.optional_field == 123
        assert args.optional_str == "custom"


class TestArgumentGroupFactoryList:
    """Test handling of list types."""

    def test_list_fields_with_default_factory(self):
        """Test that list fields use nargs='+'."""
        parser = ArgumentParser()
        factory = ArgumentGroupFactory(ConfigWithList)

        factory.build_group(parser, title="Test Group")

        # Default values
        args = parser.parse_args([])
        assert args.tags == []
        assert args.numbers == [1, 2, 3]

        # Provided values
        args = parser.parse_args(['--tags', 'tag1', 'tag2', 'tag3', '--numbers', '10', '20', '30'])
        assert args.tags == ['tag1', 'tag2', 'tag3']
        assert args.numbers == [10, 20, 30]


class TestArgumentGroupFactoryLiteral:
    """Test handling of Literal types."""

    def test_literal_fields_have_choices(self):
        """Test that Literal types create choice constraints."""
        parser = ArgumentParser()
        factory = ArgumentGroupFactory(ConfigWithLiteral)

        factory.build_group(parser, title="Test Group")

        # Default values
        args = parser.parse_args([])
        assert args.mode == "train"
        assert args.precision == 32

        # Valid choices
        args = parser.parse_args(['--mode', 'eval', '--precision', '16'])
        assert args.mode == "eval"
        assert args.precision == 16

    def test_literal_fields_reject_invalid_choices(self):
        """Test that invalid Literal choices are rejected."""
        parser = ArgumentParser()
        factory = ArgumentGroupFactory(ConfigWithLiteral)

        factory.build_group(parser, title="Test Group")

        # Invalid choice should raise error
        with pytest.raises(SystemExit):
            parser.parse_args(['--mode', 'invalid'])

        with pytest.raises(SystemExit):
            parser.parse_args(['--precision', '64'])


class TestArgumentGroupFactoryHelpers:
    """Test helper methods."""

    def test_format_arg_name_basic(self):
        """Test basic argument name formatting."""
        factory = ArgumentGroupFactory(DummyConfig)

        assert factory._format_arg_name("simple") == "--simple"
        assert factory._format_arg_name("with_underscore") == "--with-underscore"
        assert factory._format_arg_name("multiple_under_scores") == "--multiple-under-scores"

    def test_format_arg_name_with_prefix(self):
        """Test argument name formatting with prefix."""
        factory = ArgumentGroupFactory(DummyConfig)

        assert factory._format_arg_name("feature", prefix="no") == "--no-feature"
        assert factory._format_arg_name("feature", prefix="disable") == "--disable-feature"
        assert factory._format_arg_name("multi_word", prefix="no") == "--no-multi-word"

    def test_extract_type_primitive(self):
        """Test type extraction for primitive types."""
        factory = ArgumentGroupFactory(DummyConfig)

        assert factory._extract_type(int) == {"type": int}
        assert factory._extract_type(str) == {"type": str}
        assert factory._extract_type(float) == {"type": float}

    def test_extract_type_optional(self):
        """Test type extraction for Optional types."""
        factory = ArgumentGroupFactory(DummyConfig)

        result = factory._extract_type(Optional[int])
        assert result == {"type": int}

        result = factory._extract_type(Optional[str])
        assert result == {"type": str}

    @pytest.mark.parametrize('annotation', [int | None, None | int, Union[None, int]])
    def test_extract_type_optional_order(self, annotation):
        factory = ArgumentGroupFactory(DummyConfig)
        assert factory._extract_type(annotation) == {"type": int}

    @pytest.mark.parametrize(
        'annotation', [int | list[int | None] | None, int | None | list[int | None]]
    )
    def test_extract_type_ambiguous_union_needs_metadata(self, annotation):
        factory = ArgumentGroupFactory(DummyConfig)
        with pytest.raises(TypeInferenceError, match="Unions not supported by argparse"):
            factory._extract_type(annotation)

    def test_extract_type_list(self):
        """Test type extraction for list types."""
        factory = ArgumentGroupFactory(DummyConfig)

        result = factory._extract_type(list[int])
        assert result == {"type": int, "nargs": "+"}

        result = factory._extract_type(list[str])
        assert result == {"type": str, "nargs": "+"}

    def test_extract_type_variable_length_tuple(self):
        """Test type extraction for variable-length tuples of one type."""
        factory = ArgumentGroupFactory(DummyConfig)

        assert factory._extract_type(tuple[str, ...]) == {"type": str, "nargs": "+"}
        with pytest.raises(TypeInferenceError, match="Unsupported type"):
            factory._extract_type(tuple[str, int])

    def test_extract_type_literal(self):
        """Test type extraction for Literal types."""
        factory = ArgumentGroupFactory(DummyConfig)

        result = factory._extract_type(Literal["a", "b", "c"])
        assert result == {"type": str, "choices": ("a", "b", "c")}

        result = factory._extract_type(Literal[1, 2, 3])
        assert result == {"type": int, "choices": (1, 2, 3)}


@dataclass
class ConfigWithArgparseMeta:
    """Config with argparse_meta metadata for testing overrides."""

    custom_help: str = field(
        default="default_value",
        metadata={"argparse_meta": {"help": "Custom help text from metadata"}},
    )
    """Original help text"""

    custom_type: str = field(default="100", metadata={"argparse_meta": {"type": int}})
    """Field with type override"""

    custom_default: str = field(
        default="original_default", metadata={"argparse_meta": {"default": "overridden_default"}}
    )
    """Field with default override"""

    custom_choices: str = field(
        default="option1",
        metadata={"argparse_meta": {"choices": ["option1", "option2", "option3"]}},
    )
    """Field with choices override"""

    custom_dest: str = field(
        default="value", metadata={"argparse_meta": {"dest": "renamed_destination"}}
    )
    """Field with dest override"""

    custom_action: bool = field(
        default=False,
        metadata={"argparse_meta": {"action": "store_const", "const": "special_value"}},
    )
    """Field with custom action override"""

    multiple_overrides: int = field(
        default=42,
        metadata={
            "argparse_meta": {
                "type": str,
                "help": "Multiple overrides applied",
                "default": "999",
                "dest": "multi_override_dest",
            }
        },
    )
    """Field with multiple metadata overrides"""

    nargs_override: str = field(default="single", metadata={"argparse_meta": {"nargs": "?"}})
    """Field with nargs override"""


@dataclass
class ConfigWithUnsupportedCallables:
    """Config with argparse_meta metadata for testing overrides."""

    unsupported_type: Optional[Callable] = None
    """Cannot take a callable over CLI"""

    unsupported_with_metadata: Optional[Callable] = field(
        default=None, metadata={"argparse_meta": {"type": int, "choices": (0, 1, 2)}}
    )
    """This argument should be 0, 1, or 2. The appropriate
    Callable will be set by some other logic.
    """


@dataclass
class ConfigWithUnsupportedUnions:
    """Config with argparse_meta metadata for testing overrides."""

    unsupported_type: Union[int, str] = 0
    """Cannot infer type of a Union"""

    unsupported_with_metadata: Union[int, str] = field(
        default=0, metadata={"argparse_meta": {"type": str, "choices": ("foo", "bar")}}
    )
    """Metadata should take precedence over the exception caused by Union"""


class TestArgumentGroupFactoryArgparseMeta:
    """Test argparse_meta metadata override functionality."""

    def test_help_override(self):
        """Test that argparse_meta can override help text."""
        parser = ArgumentParser()
        factory = ArgumentGroupFactory(ConfigWithArgparseMeta)

        factory.build_group(parser, title="Test Group")

        # Find the action for this argument
        for action in parser._actions:
            if hasattr(action, 'dest') and action.dest == 'custom_help':
                assert action.help == "Custom help text from metadata"
                return

        pytest.fail("custom_help argument not found")

    def test_type_override(self):
        """Test that argparse_meta can override argument type."""
        parser = ArgumentParser()
        factory = ArgumentGroupFactory(ConfigWithArgparseMeta)

        factory.build_group(parser, title="Test Group")

        # Parse with integer value (metadata overrides type to int)
        args = parser.parse_args(['--custom-type', '42'])

        # Should be parsed as int, not str
        assert isinstance(args.custom_type, int)
        assert args.custom_type == 42

    def test_default_override(self):
        """Test that argparse_meta can override default value."""
        parser = ArgumentParser()
        factory = ArgumentGroupFactory(ConfigWithArgparseMeta)

        factory.build_group(parser, title="Test Group")

        # Parse with no arguments
        args = parser.parse_args([])

        # Should use metadata default, not field default
        assert args.custom_default == "overridden_default"

    def test_choices_override(self):
        """Test that argparse_meta can override choices."""
        parser = ArgumentParser()
        factory = ArgumentGroupFactory(ConfigWithArgparseMeta)

        factory.build_group(parser, title="Test Group")

        # Valid choice from metadata
        args = parser.parse_args(['--custom-choices', 'option2'])
        assert args.custom_choices == "option2"

        # Invalid choice should fail
        with pytest.raises(SystemExit):
            parser.parse_args(['--custom-choices', 'invalid_option'])

    def test_dest_override(self):
        """Test that argparse_meta can override destination name."""
        parser = ArgumentParser()
        factory = ArgumentGroupFactory(ConfigWithArgparseMeta)

        factory.build_group(parser, title="Test Group")

        args = parser.parse_args(['--custom-dest', 'test_value'])

        # Should be stored in renamed destination
        assert hasattr(args, 'renamed_destination')
        assert args.renamed_destination == "test_value"

    def test_action_override(self):
        """Test that argparse_meta can override action."""
        parser = ArgumentParser()
        factory = ArgumentGroupFactory(ConfigWithArgparseMeta)

        factory.build_group(parser, title="Test Group")

        # With custom action=store_const and const="special_value"
        args = parser.parse_args(['--custom-action'])
        assert args.custom_action == "special_value"

        # Without flag, should use default
        args = parser.parse_args([])
        assert args.custom_action == False

    def test_multiple_overrides(self):
        """Test that multiple argparse_meta overrides work together."""
        parser = ArgumentParser()
        factory = ArgumentGroupFactory(ConfigWithArgparseMeta)

        factory.build_group(parser, title="Test Group")

        # Parse with no arguments to check default override
        args = parser.parse_args([])

        # Check all overrides applied
        assert hasattr(args, 'multi_override_dest')
        assert args.multi_override_dest == "999"  # default override

        # Parse with value to check type override
        args = parser.parse_args(['--multiple-overrides', 'text_value'])
        assert isinstance(args.multi_override_dest, str)  # type override
        assert args.multi_override_dest == "text_value"

        # Check help override was applied
        for action in parser._actions:
            if hasattr(action, 'dest') and action.dest == 'multi_override_dest':
                assert action.help == "Multiple overrides applied"
                break

    def test_nargs_override(self):
        """Test that argparse_meta can override nargs."""
        parser = ArgumentParser()
        factory = ArgumentGroupFactory(ConfigWithArgparseMeta)

        factory.build_group(parser, title="Test Group")

        # With nargs='?', argument is optional
        args = parser.parse_args(['--nargs-override'])
        assert args.nargs_override is None  # No value provided with '?'

        # With value
        args = parser.parse_args(['--nargs-override', 'provided_value'])
        assert args.nargs_override == "provided_value"

        # Without flag at all, should use default
        args = parser.parse_args([])
        assert args.nargs_override == "single"

    def test_metadata_takes_precedence_over_inference(self):
        """Test that metadata has highest precedence over type inference."""
        parser = ArgumentParser()
        factory = ArgumentGroupFactory(ConfigWithArgparseMeta)

        # Build kwargs for custom_type field which is str but metadata says int
        from dataclasses import fields as dc_fields

        for f in dc_fields(ConfigWithArgparseMeta):
            if f.name == 'custom_type':
                kwargs = factory._build_argparse_kwargs_from_field(f)
                # Metadata type should override inferred type
                assert kwargs['type'] == int
                break

    def test_unhandled_unsupported_callables(self):
        """Test that an unsupported type produces a TypInferenceError."""
        parser = ArgumentParser()
        factory = ArgumentGroupFactory(
            ConfigWithUnsupportedCallables, exclude=["unsupported_with_metadata"]
        )

        with pytest.raises(TypeInferenceError, match="Unsupported type"):
            factory.build_group(parser, title="Test Group")

    def test_handled_unsupported_callables(self):
        """Test an attribute with an unsupported type that has type info in the metadata."""
        parser = ArgumentParser()
        factory = ArgumentGroupFactory(ConfigWithUnsupportedCallables, exclude=["unsupported_type"])

        factory.build_group(parser, title="Test Group")

        args = parser.parse_args(['--unsupported-with-metadata', '0'])
        assert args.unsupported_with_metadata == 0

    def test_unhandled_unsupported_unions(self):
        """Test that an unsupported type produces a TypInferenceError."""
        parser = ArgumentParser()
        factory = ArgumentGroupFactory(
            ConfigWithUnsupportedUnions, exclude=["unsupported_with_metadata"]
        )

        with pytest.raises(TypeInferenceError, match="Unions not supported by argparse"):
            factory.build_group(parser, title="Test Group")

    def test_handled_unsupported_unions(self):
        """Test an attribute with an unsupported type that has type info in the metadata."""
        parser = ArgumentParser(exit_on_error=False)
        factory = ArgumentGroupFactory(ConfigWithUnsupportedUnions, exclude=["unsupported_type"])

        factory.build_group(parser, title="Test Group")

        args = parser.parse_args(['--unsupported-with-metadata', 'foo'])
        assert args.unsupported_with_metadata == 'foo'

        with pytest.raises(ArgumentError, match="invalid choice"):
            args = parser.parse_args(['--unsupported-with-metadata', 'baz'])

    def test_eval_iters_cli_remains_scalar(self, capsys):
        from megatron.training.config import ValidationConfig

        parser = ArgumentParser(exit_on_error=False)
        ArgumentGroupFactory(ValidationConfig).build_group(parser)

        assert parser.parse_args([]).eval_iters == 100
        assert parser.parse_args(['--eval-iters', '7']).eval_iters == 7
        with pytest.raises(ArgumentError, match="invalid int value"):
            parser.parse_args(['--eval-iters', 'invalid'])
        assert ValidationConfig(eval_iters=[7, None]).eval_iters == [7, None]
        assert 'Inferring the appropriate argparse argument type' not in capsys.readouterr().out


class TestMegatronNetworkArgumentGeneration:
    """Test Megatron's TransformerConfig-derived argument group."""

    def test_balanced_dynamic_pack_state_is_not_registered_as_a_cli_arg(self):
        """The derived routing state must not be exposed as a user-provided option."""
        from megatron.core.transformer import TransformerConfig
        from megatron.training.arguments import _add_network_size_args

        parser = ArgumentParser()
        _add_network_size_args(parser)

        destinations = {action.dest for action in parser._actions}
        assert "dsa_cp_balance_indexer_graph_dynamic_packs" not in destinations
        assert (
            "dsa_cp_balance_indexer_graph_dynamic_packs"
            not in TransformerConfig.__dataclass_fields__
        )

    @staticmethod
    def _parser() -> ArgumentParser:
        from megatron.training.arguments import _add_network_size_args

        return _add_network_size_args(ArgumentParser(exit_on_error=False))

    def test_transformer_callback_fields_are_not_registered_as_cli_args(self):
        """Callback fields are runtime hooks, not CLI-provided values."""
        from megatron.training.arguments import _add_network_size_args

        parser = ArgumentParser()
        _add_network_size_args(parser)

        destinations = {action.dest for action in parser._actions}
        callback_fields = {
            "timers",
            "finalize_model_grads_func",
            "grad_scale_func",
            "moe_grad_scale_func",
            "no_sync_func",
            "grad_sync_func",
            "param_sync_func",
        }

        assert destinations.isdisjoint(callback_fields)
        args = parser.parse_args([])
        for field_name in callback_fields:
            assert not hasattr(args, field_name)

    def test_mhc_fused_backend_is_exposed_as_config_choice(self):
        assert self._parser().parse_args([]).mhc_fused_backend == "auto"

        args = self._parser().parse_args(["--mhc-fused-backend", "native"])

        assert args.mhc_fused_backend == "native"

    def test_mhc_fused_backend_rejects_unknown_choice(self):
        with pytest.raises(ArgumentError, match="invalid choice"):
            self._parser().parse_args(["--mhc-fused-backend", "cuda"])

    def test_keep_mtp_in_bf16_flag(self):
        assert self._parser().parse_args([]).keep_mtp_in_bf16 is False
        assert self._parser().parse_args(["--keep-mtp-in-bf16"]).keep_mtp_in_bf16

    def test_train_full_dataset_flag(self):
        from megatron.training.arguments import _add_training_args
        from megatron.training.config import TrainingConfig

        # This remains a CLI option until dataset options get their own config.
        assert "train_full_dataset" not in TrainingConfig.__dataclass_fields__
        parser = _add_training_args(ArgumentParser(exit_on_error=False))
        assert parser.parse_args([]).train_full_dataset is False
        assert parser.parse_args(["--train-full-dataset"]).train_full_dataset is True

    def test_hybrid_layer_pattern_help_lists_every_public_symbol(self):
        """The public help must describe every symbol accepted by the pattern parser."""
        from megatron.training.arguments import _add_experimental_args

        parser = _add_experimental_args(ArgumentParser())
        action = next(action for action in parser._actions if action.dest == "hybrid_layer_pattern")
        for symbol_and_name in (
            "M (mamba)",
            "G (gdn)",
            "K (kda)",
            "* (attention)",
            "D (dsa)",
            "+ (mla)",
            "- (mlp)",
            "E (moe)",
        ):
            assert symbol_and_name in action.help


def test_sft_loss_log_mode_argument():
    from megatron.training.arguments import _add_sft_args

    parser = _add_sft_args(ArgumentParser(exit_on_error=False))
    assert parser.parse_args([]).sft_loss_log_mode == "token-weighted"
    assert (
        parser.parse_args(["--sft-loss-log-mode", "microbatch"]).sft_loss_log_mode == "microbatch"
    )


class TestMegatronMLAArgumentGeneration:
    """Test Megatron's manually registered MLA arguments."""

    @staticmethod
    def _parser() -> ArgumentParser:
        from megatron.training.arguments import _add_mla_args

        return _add_mla_args(ArgumentParser())

    def test_original_max_position_embeddings_parser(self):
        """The MLA YaRN context length has the expected default and accepts overrides."""
        parser = self._parser()

        assert parser.parse_args([]).original_max_position_embeddings == 4096
        assert (
            parser.parse_args(
                ['--original-max-position-embeddings', '65536']
            ).original_max_position_embeddings
            == 65536
        )

    def test_original_max_position_embeddings_reaches_mla_config(self):
        """A validated non-default CLI value is propagated to MLATransformerConfig."""
        argv = [
            'test_argument_utils.py',
            '--multi-latent-attention',
            '--num-layers',
            '2',
            '--hidden-size',
            '128',
            '--num-attention-heads',
            '8',
            '--micro-batch-size',
            '1',
            '--seq-length',
            '32',
            '--max-position-embeddings',
            '65536',
            '--original-max-position-embeddings',
            '65536',
        ]
        with patch('sys.argv', argv):
            args = validate_args(parse_args())

        config = core_transformer_config_from_args(args)

        assert config.original_max_position_embeddings == 65536

    def test_d_symbol_defaults_to_dsa(self):
        """The D symbol keeps its existing DSA default when no variant is specified."""
        argv = [
            'test_argument_utils.py',
            '--hybrid-layer-pattern',
            'D',
            '--disable-bias-linear',
            '--hidden-size',
            '128',
            '--num-attention-heads',
            '8',
            '--micro-batch-size',
            '1',
            '--seq-length',
            '32',
            '--max-position-embeddings',
            '32',
        ]
        with patch('sys.argv', argv):
            args = validate_args(parse_args())

        config = core_transformer_config_from_args(args)

        assert config.experimental_attention_variant == 'dsa'

    def test_dsv4_hybrid_arguments_reach_mla_config(self):
        """The D symbol preserves DSv4 mode and propagates MLA-specific arguments."""
        argv = [
            'test_argument_utils.py',
            '--hybrid-layer-pattern',
            'D',
            '--experimental-attention-variant',
            'dsv4_hybrid',
            '--attention-latent-norm-epsilon',
            '1e-5',
            '--csa-compress-ratios',
            '[4]',
            '--q-lora-rank',
            '32',
            '--output-projection-groups',
            '4',
            '--output-projection-lora-rank',
            '64',
            '--hidden-size',
            '128',
            '--num-attention-heads',
            '8',
            '--micro-batch-size',
            '1',
            '--seq-length',
            '32',
            '--max-position-embeddings',
            '32',
        ]
        with patch('sys.argv', argv):
            args = validate_args(parse_args())

        config = core_transformer_config_from_args(args)

        assert config.experimental_attention_variant == 'dsv4_hybrid'
        assert config.attention_latent_norm_epsilon == pytest.approx(1e-5)
        assert config.output_projection_groups == 4
        assert config.output_projection_lora_rank == 64

    @pytest.mark.parametrize(
        "variant,pattern,expected_ratios",
        [
            (None, "C", [4]),
            ("dsv4_hybrid", "H", [128]),
            (None, "W", [0]),
            ("dsa", "W", None),
            ("dsa", "M-/C-", None),
        ],
    )
    def test_dsv4_symbols_validate_variant_and_ratios(self, variant, pattern, expected_ratios):
        """C/H/W in either decoder or MTP require normalized DSv4 configuration."""
        argv = [
            'test_argument_utils.py',
            '--hybrid-layer-pattern',
            pattern,
            '--disable-bias-linear',
            '--position-embedding-type',
            'rope',
            '--q-lora-rank',
            '32',
            '--hidden-size',
            '128',
            '--num-attention-heads',
            '8',
            '--micro-batch-size',
            '1',
            '--seq-length',
            '32',
            '--max-position-embeddings',
            '32',
        ]
        if variant is not None:
            argv.extend(['--experimental-attention-variant', variant])
        with patch('sys.argv', argv):
            args = validate_args(parse_args())

        if variant not in (None, 'dsv4_hybrid'):
            with pytest.raises(ValueError, match="C/H/W attention requires.*dsv4_hybrid"):
                core_transformer_config_from_args(args)
            return

        config = core_transformer_config_from_args(args)

        assert args.multi_latent_attention is True
        assert args.csa_compress_ratios == expected_ratios
        assert config.experimental_attention_variant == 'dsv4_hybrid'
        assert config.csa_compress_ratios == expected_ratios
        assert config.qk_head_dim == config.v_head_dim - config.qk_pos_emb_head_dim
        assert config.kv_lora_rank == config.qk_head_dim


class TestMegatronMixedPrecisionArguments:
    """Test language-model logit dtype CLI choices."""

    @staticmethod
    def _parser() -> ArgumentParser:
        from megatron.training.arguments import _add_mixed_precision_args

        return _add_mixed_precision_args(ArgumentParser(exit_on_error=False))

    def test_logit_dtype_defaults_to_input_dtype(self):
        args = self._parser().parse_args([])
        assert args.logit_dtype is None

    @pytest.mark.parametrize("dtype", ["bf16", "fp32"])
    def test_logit_dtype_accepts_supported_choices(self, dtype):
        args = self._parser().parse_args(["--output-logit-dtype", dtype])
        assert args.logit_dtype == dtype

    def test_logit_dtype_rejects_fp16(self):
        with pytest.raises(ArgumentError, match="invalid choice"):
            self._parser().parse_args(["--output-logit-dtype", "fp16"])


# ---------------------------------------------------------------------------
# Tests for pretrain_cfg_container_from_args
# ---------------------------------------------------------------------------


def _make_args(**overrides):
    """Build CLI defaults with a small valid callback model.

    These fields have non-trivial CLI→config name mappings or boolean inversions
    that pretrain_cfg_container_from_args handles explicitly.
    """

    parser = ArgumentParser()
    add_megatron_arguments(parser)
    defaults = vars(parser.parse_args([]))
    defaults.update(
        {
            "num_layers": 2,
            "hidden_size": 16,
            "num_attention_heads": 4,
            "max_position_embeddings": 64,
            "params_dtype": torch.float32,
            # CheckpointConfig boolean inversions (legacy-style --no-* flags)
            "no_save_optim": False,
            "no_save_rng": False,
            "no_load_optim": False,
            "no_load_rng": False,
            # CheckpointConfig custom argparse dest names
            "ckpt_fully_parallel_save": True,
            "ckpt_fully_parallel_load": False,
            # ProfilingConfig: use_nsys_profiler is exposed as --profile on the CLI
            "profile": False,
            # RerunStateMachineConfig: field is check_for_nan_in_loss, CLI flag is check_for_nan_in_loss_and_grad
            "check_for_nan_in_loss_and_grad": True,
        }
    )
    defaults.update(overrides)
    return Namespace(**defaults)


def _make_ddp_args(**overrides):
    """Build the minimum Namespace required by get_megatron_ddp_config."""
    defaults = {
        "accumulate_allreduce_grads_in_fp32": False,
        "check_for_nan_in_loss_and_grad": False,
        "check_for_large_grads": False,
        "ddp_num_buckets": None,
        "ddp_bucket_size": None,
        "ddp_pad_buckets_for_high_nccl_busbw": False,
        "ddp_reduce_scatter_with_fp32_accumulation": False,
        "ddp_param_name_patterns_for_fp32_local_accumulation": [],
        "ddp_average_in_collective": False,
        "megatron_fsdp_main_params_dtype": None,
        "megatron_fsdp_main_grads_dtype": None,
        "megatron_fsdp_grad_comm_dtype": None,
        "use_precision_aware_optimizer": False,
        "use_megatron_fsdp": False,
        "cuda_graph_impl": "none",
    }
    defaults.update(overrides)
    return Namespace(**defaults)


@pytest.fixture
def mock_optimizer_config():
    return OptimizerConfig()


@pytest.fixture
def mock_ddp_config():
    return MagicMock(spec=DistributedDataParallelConfig)


@pytest.fixture
def patch_training_helpers(mock_optimizer_config, mock_ddp_config):
    """Patch the two helper functions called by pretrain_cfg_container_from_args."""
    with patch(
        "megatron.training.argument_utils.get_megatron_ddp_config", return_value=mock_ddp_config
    ):
        yield


class TestPretrainContainerFromArgsStructure:
    """Test the top-level structure of the object returned by pretrain_cfg_container_from_args."""

    def test_returns_pretrain_config_container(self, patch_training_helpers):
        result = pretrain_cfg_container_from_args(_make_args())
        assert isinstance(result, PretrainConfigContainer)

    @patch("megatron.training.argument_utils.get_megatron_ddp_config")
    def test_ddp_config_comes_from_helper(self, mock_ddp):
        """Test that ddp config comes from get_megatron_ddp_config."""
        mock_ddp_instance = MagicMock(spec=DistributedDataParallelConfig)
        mock_ddp.return_value = mock_ddp_instance
        args = _make_args()
        result = pretrain_cfg_container_from_args(args)
        mock_ddp.assert_called_once_with(args, use_torch_fsdp2=False)
        assert result.ddp is mock_ddp_instance

    @pytest.mark.parametrize("enabled", [False, True])
    def test_distributed_cli_flags_keep_their_config_owners(self, monkeypatch, enabled):
        args = _make_args(use_megatron_fsdp=enabled, fake_process_group=enabled)

        cfg = pretrain_cfg_container_from_args(args)

        assert args.use_megatron_fsdp is enabled
        assert cfg.ddp.use_megatron_fsdp is enabled
        assert cfg.dist.fake_process_group is enabled
        assert not hasattr(cfg.dist, "use_megatron_fsdp")

    @pytest.mark.parametrize(
        "flags, delayed",
        [
            ([], False),
            (["--delay-wgrad-compute"], True),
            (["--overlap-dispatch-backward-with-experts-wgrad"], True),
        ],
    )
    def test_ddp_hooks_follow_delayed_expert_wgrad(self, flags, delayed):
        """Both flags delay TE's expert wgrad to backward_dw(), where DDP's hooks must fire."""
        from megatron.training.argument_utils import get_megatron_ddp_config

        parser = ArgumentParser()
        add_megatron_arguments(parser)
        args = parser.parse_args(flags)

        assert get_megatron_ddp_config(args, use_torch_fsdp2=False).delay_wgrad_compute is delayed


class TestDDPConfigMapping:
    """Test argparse Namespace → DistributedDataParallelConfig mapping."""

    def test_cpu_backup_disable_fields_map_from_args(self):
        from megatron.training.argument_utils import get_megatron_ddp_config

        args = _make_ddp_args(
            disable_grad_buffers_cpu_backup=True, disable_param_buffers_cpu_backup=True
        )

        config = get_megatron_ddp_config(args, use_torch_fsdp2=False)

        assert config.disable_grad_buffers_cpu_backup is True
        assert config.disable_param_buffers_cpu_backup is True

    def test_cpu_backup_disable_cli_flags_map_to_ddp_config(self):
        from megatron.training.argument_utils import get_megatron_ddp_config
        from megatron.training.arguments import _add_distributed_args

        parser = _add_distributed_args(ArgumentParser())
        parsed_args = parser.parse_args(
            ["--disable-grad-buffers-cpu-backup", "--disable-param-buffers-cpu-backup"]
        )
        args = _make_ddp_args(**vars(parsed_args))

        config = get_megatron_ddp_config(args, use_torch_fsdp2=False)

        assert config.disable_grad_buffers_cpu_backup is True
        assert config.disable_param_buffers_cpu_backup is True


def test_sync_preserves_muon_and_mla_cli_options():
    """Dev Muon options and legacy MLA spellings remain reachable through the CLI."""
    parser = add_megatron_arguments(ArgumentParser())
    args = parser.parse_args(
        [
            "--muon-split-qkv-per-head",
            "--muon-split-mla-qkv",
            "--o-groups",
            "4",
            "--o-lora-rank",
            "64",
        ]
    )
    assert args.muon_split_qkv_per_head
    assert args.muon_split_mla_qkv
    assert args.output_projection_groups == 4
    assert args.output_projection_lora_rank == 64


@pytest.mark.parametrize("native_model", [False, True])
@pytest.mark.parametrize("valid", [False, True])
@pytest.mark.parametrize("constraint", ["vpp", "grouped_weights"])
def test_optimizer_model_constraints_use_the_model_owner(native_model, valid, constraint):
    args = _make_args(moe_grouped_gemm=True, moe_use_grouped_tensor=True)
    args.micro_batch_size = 1
    args.global_batch_size = 1
    # The step-overlap path needs the torch format; the layer-wise optimizer rejects it.
    args.ckpt_format = "torch" if constraint == "vpp" else "torch_dist"
    args.use_distributed_optimizer = True
    args.optimizer = "adam" if constraint == "vpp" else "muon"
    args.overlap_param_gather = constraint == "vpp"
    args.overlap_grad_reduce = constraint == "vpp"
    args.overlap_param_gather_with_optimizer_step = constraint == "vpp"
    model_inputs = dict(
        virtual_pipeline_model_parallel_size=2 if valid else None,
        moe_single_grouped_weight=not valid,
    )
    # Native model values must win even when the old args disagree.
    args_valid = not valid if native_model else valid
    args.virtual_pipeline_model_parallel_size = 2 if args_valid else None
    args.moe_single_grouped_weight = not args_valid
    model = None
    if native_model:
        # Callback models do not proxy TransformerConfig attributes at the top level.
        transformer = TransformerConfig(num_layers=2, hidden_size=16, num_attention_heads=4)
        transformer.virtual_pipeline_model_parallel_size = model_inputs[
            "virtual_pipeline_model_parallel_size"
        ]
        transformer.moe_single_grouped_weight = model_inputs["moe_single_grouped_weight"]
        model = BertModelConfig(transformer=transformer, seq_length=64)
    message = "interleaved pipeline" if constraint == "vpp" else "single-grouped-weight"
    with nullcontext() if valid else pytest.raises(AssertionError, match=message):
        cfg = pretrain_cfg_container_from_args(args, model_cfg=model)
        cfg.validate()


@pytest.mark.parametrize("layout", [None, "padded", "compact"])
def test_layer_wise_param_layout_cli(monkeypatch, layout):
    argv = ["train", "--optimizer", "muon", "--use-distributed-optimizer"]
    if layout is not None:
        argv.extend(["--layer-wise-param-layout", layout])
    monkeypatch.setattr(sys, "argv", argv)
    config = _default_config_from_args(OptimizerConfig, parse_args())
    assert config.layer_wise_param_layout == (layout or "padded")


@pytest.mark.parametrize("param_gather,step_overlap", [(True, True), (True, False), (False, True)])
def test_mxfp8_param_gather_optimizer_step_overlap(monkeypatch, param_gather, step_overlap):
    args = _minimal_training_args(monkeypatch)
    args.optimizer = "adam"
    args.use_distributed_optimizer = True
    args.bf16 = True
    args.fp8 = "e4m3"
    args.fp8_recipe = "mxfp8"
    args.fp8_param_gather = param_gather
    args.overlap_grad_reduce = True
    args.overlap_param_gather = True
    args.overlap_param_gather_with_optimizer_step = step_overlap

    if param_gather and step_overlap:
        message = (
            r"--overlap-param-gather-with-optimizer-step.*--fp8-recipe mxfp8.*--fp8-param-gather"
        )
        with pytest.raises(ValueError, match=message):
            validate_args(args)
    else:
        validate_args(args)
        assert args.reuse_grad_buf_for_mxfp8_param_ag is param_gather


@pytest.mark.parametrize("optimizer", ["adam", "sgd", "muon", "dist_muon"])
def test_legacy_checkpoint_gloo_requirement_uses_effective_optimizer(monkeypatch, optimizer):
    args = _minimal_training_args(monkeypatch)
    args.optimizer = optimizer
    args.use_distributed_optimizer = True
    args.use_gloo_process_groups = False
    args.ckpt_format = "torch"
    with pytest.raises(AssertionError) if optimizer in ("adam", "sgd") else nullcontext():
        validate_args(args)


@pytest.mark.parametrize(
    ("optimizer", "distributed", "layer_wise"),
    [
        ("adam", True, False),
        ("muon", True, False),
        ("dist_muon", False, False),
        ("muon", False, True),
    ],
)
def test_mem_efficient_reshardable_checkpoint_gloo_requirement(
    monkeypatch, optimizer, distributed, layer_wise
):
    """Every optimizer that builds a DistributedOptimizer needs Gloo for the mem-efficient
    fully reshardable format, including the one both LayerWise layouts build for Muon."""
    args = _minimal_training_args(monkeypatch)
    args.optimizer = optimizer
    args.use_distributed_optimizer = distributed
    args.use_layer_wise_distributed_optimizer = layer_wise
    args.use_gloo_process_groups = False
    args.ckpt_format = "torch_dist"
    args.dist_ckpt_optim_fully_reshardable = True
    args.distrib_optim_fully_reshardable_mem_efficient = True
    with pytest.raises(AssertionError, match="fully-reshardable-mem-efficient"):
        validate_args(args)


class TestCheckpointConfigMapping:
    """Test the boolean inversions and custom dest mappings for CheckpointConfig."""

    def test_no_save_optim_false_means_save_optim_true(self, patch_training_helpers):
        result = pretrain_cfg_container_from_args(_make_args(no_save_optim=False))
        assert result.checkpoint.save_optim is True

    def test_no_save_optim_true_means_save_optim_false(self, patch_training_helpers):
        result = pretrain_cfg_container_from_args(_make_args(no_save_optim=True))
        assert result.checkpoint.save_optim is False

    def test_no_save_rng_false_means_save_rng_true(self, patch_training_helpers):
        result = pretrain_cfg_container_from_args(_make_args(no_save_rng=False))
        assert result.checkpoint.save_rng is True

    def test_no_save_rng_true_means_save_rng_false(self, patch_training_helpers):
        result = pretrain_cfg_container_from_args(_make_args(no_save_rng=True))
        assert result.checkpoint.save_rng is False

    def test_no_load_optim_false_means_load_optim_true(self, patch_training_helpers):
        result = pretrain_cfg_container_from_args(_make_args(no_load_optim=False))
        assert result.checkpoint.load_optim is True

    def test_no_load_optim_true_means_load_optim_false(self, patch_training_helpers):
        result = pretrain_cfg_container_from_args(_make_args(no_load_optim=True))
        assert result.checkpoint.load_optim is False

    def test_no_load_rng_false_means_load_rng_true(self, patch_training_helpers):
        result = pretrain_cfg_container_from_args(_make_args(no_load_rng=False))
        assert result.checkpoint.load_rng is True

    def test_no_load_rng_true_means_load_rng_false(self, patch_training_helpers):
        result = pretrain_cfg_container_from_args(_make_args(no_load_rng=True))
        assert result.checkpoint.load_rng is False

    def test_ckpt_fully_parallel_save_mapping(self, patch_training_helpers):
        """ckpt_fully_parallel_save in args maps to fully_parallel_save in CheckpointConfig."""
        assert (
            pretrain_cfg_container_from_args(
                _make_args(ckpt_fully_parallel_save=True)
            ).checkpoint.fully_parallel_save
            is True
        )
        assert (
            pretrain_cfg_container_from_args(
                _make_args(ckpt_fully_parallel_save=False)
            ).checkpoint.fully_parallel_save
            is False
        )

    def test_ckpt_fully_parallel_load_mapping(self, patch_training_helpers):
        """ckpt_fully_parallel_load in args maps to fully_parallel_load in CheckpointConfig."""
        assert (
            pretrain_cfg_container_from_args(
                _make_args(ckpt_fully_parallel_load=True)
            ).checkpoint.fully_parallel_load
            is True
        )
        assert (
            pretrain_cfg_container_from_args(
                _make_args(ckpt_fully_parallel_load=False)
            ).checkpoint.fully_parallel_load
            is False
        )

    def test_direct_checkpoint_fields_from_args(self, patch_training_helpers):
        """Checkpoint fields with 1-to-1 name mapping are pulled directly from args."""
        args = _make_args(save="/path/to/save", load="/path/to/load", save_interval=500)
        result = pretrain_cfg_container_from_args(args)
        assert result.checkpoint.save == "/path/to/save"
        assert result.checkpoint.load == "/path/to/load"
        assert result.checkpoint.save_interval == 500


class TestProfilingConfigMapping:
    """Test the --profile → use_nsys_profiler mapping for ProfilingConfig."""

    def test_profile_false_disables_nsys_profiler(self, patch_training_helpers):
        result = pretrain_cfg_container_from_args(_make_args(profile=False))
        assert result.profiling.use_nsys_profiler is False

    def test_profile_true_enables_nsys_profiler(self, patch_training_helpers):
        result = pretrain_cfg_container_from_args(_make_args(profile=True))
        assert result.profiling.use_nsys_profiler is True

    def test_direct_profiling_fields_from_args(self, patch_training_helpers):
        """Profiling fields with 1-to-1 name mapping are pulled directly from args."""
        args = _make_args(profile_step_start=5, profile_step_end=15)
        result = pretrain_cfg_container_from_args(args)
        assert result.profiling.profile_step_start == 5
        assert result.profiling.profile_step_end == 15


class TestRerunStateMachineConfigMapping:
    """Test the check_for_nan_in_loss_and_grad → check_for_nan_in_loss mapping."""

    def test_check_for_nan_true(self, patch_training_helpers):
        result = pretrain_cfg_container_from_args(_make_args(check_for_nan_in_loss_and_grad=True))
        assert result.rerun_state_machine.check_for_nan_in_loss is True

    def test_check_for_nan_false(self, patch_training_helpers):
        result = pretrain_cfg_container_from_args(_make_args(check_for_nan_in_loss_and_grad=False))
        assert result.rerun_state_machine.check_for_nan_in_loss is False

    def test_direct_rerun_state_machine_fields_from_args(self, patch_training_helpers):
        """RerunStateMachineConfig fields with 1-to-1 name mapping are pulled directly from args."""
        args = _make_args(error_injection_rate=500, rerun_mode="report_determinism_stats")
        result = pretrain_cfg_container_from_args(args)
        assert result.rerun_state_machine.error_injection_rate == 500
        assert result.rerun_state_machine.rerun_mode == "report_determinism_stats"

    @pytest.mark.parametrize("mode", ["report_stats", "report_determinism_stats"])
    def test_stats_cli_spellings_resolve_to_core_mode(self, patch_training_helpers, mode):
        parser = ArgumentParser()
        add_megatron_arguments(parser)
        parsed = parser.parse_args(["--rerun-mode", mode])
        result = pretrain_cfg_container_from_args(_make_args(rerun_mode=parsed.rerun_mode))
        assert result.rerun_state_machine.rerun_mode == "report_determinism_stats"
        result.rerun_state_machine.validate()


class TestTrainingConfigMapping:
    """Test that fields are pulled from args for configs that use _default_config_from_args() directly.

    TrainingConfig is used as the representative case. The same pass-through logic applies to
    ValidationConfig, SchedulerConfig, RNGConfig, DistributedInitConfig, LoggerConfig, and
    StragglerDetectionConfig — dedicated test classes for those are only warranted if
    pretrain_cfg_container_from_args() adds special handling for them.
    """

    def test_training_fields_from_args(self, patch_training_helpers):
        args = _make_args(train_iters=1000, micro_batch_size=4, global_batch_size=64)
        result = pretrain_cfg_container_from_args(args)
        assert result.train.train_iters == 1000
        assert result.train.micro_batch_size == 4
        assert result.train.global_batch_size == 64

    def test_training_uses_defaults_when_fields_absent(self, patch_training_helpers):
        """When training fields are absent from args, TrainingConfig uses its defaults."""
        result = pretrain_cfg_container_from_args(_make_args())
        assert result.train.train_iters is None
        assert result.train.micro_batch_size is None
        assert result.train.global_batch_size is None
