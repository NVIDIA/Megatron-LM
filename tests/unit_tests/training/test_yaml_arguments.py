# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Grouped CLI YAML preserves argparse validation and explicit CLI precedence."""

import argparse

import pytest

from megatron.training.yaml_arguments import parse_yaml_args


def _parser():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--yaml-cfg")
    parser.add_argument("--hidden-size", type=int, required=True)
    parser.add_argument("--shape", nargs=3, type=int, required=True)
    parser.add_argument("--activation", choices=("gelu", "silu"), default="gelu")
    parser.add_argument("--data-path", nargs="+")
    parser.add_argument("--noise-mean", type=float, default=0.0)
    parser.add_argument("--feature", action="store_true", default=True)
    parser.add_argument("--no-cache", "--disable-cache", dest="cache_enabled", action="store_false")
    parser.add_argument("--cp-size", type=int, default=1)
    parser.add_argument("--log-interval", type=int, default=1)
    parser.add_argument("--include", action="append")
    return parser


def _parse(tmp_path, monkeypatch, document=None, cli=(), *, ignore_unknown_args=False):
    argv = ["train.py"]
    if document is not None:
        path = tmp_path / "config.yaml"
        path.write_text(document)
        argv += ["--yaml-cfg", str(path)]
    monkeypatch.setattr("sys.argv", argv + list(cli))
    return parse_yaml_args(_parser(), ignore_unknown_args=ignore_unknown_args)


def test_plain_cli_and_unknown_argument_mode(tmp_path, monkeypatch):
    cli = ("--hidden-size", "8", "--shape", "1", "2", "3")
    args = _parse(tmp_path, monkeypatch, cli=cli)
    assert (args.hidden_size, args.shape, args.yaml_cfg) == (8, [1, 2, 3], None)
    assert args.feature is True and args.cache_enabled is True
    args = _parse(
        tmp_path, monkeypatch, cli=cli + ("--foreign-option", "9"), ignore_unknown_args=True
    )
    assert isinstance(args, argparse.Namespace)
    assert args.hidden_size == 8
    with pytest.raises(SystemExit) as error:
        _parse(tmp_path, monkeypatch, cli=cli + ("--foreign-option", "9"))
    assert error.value.code == 2


def test_yaml_lists_booleans_and_cli_overrides(tmp_path, monkeypatch):
    document = """
model:
  hidden_size: 16
  shape: [2, 4, 6]
  activation: silu
data:
  data_path: ["/cache with spaces", "/other"]
noise:
  noise_mean: -0.75
training:
  feature: false
parallel:
  cp_size: 2
checkpoint:
  no_cache: false
logging:
  log_interval: 5
"""
    args = _parse(tmp_path, monkeypatch, document)
    assert (args.hidden_size, args.shape, args.activation) == (16, [2, 4, 6], "silu")
    assert args.data_path == ["/cache with spaces", "/other"]
    assert (args.noise_mean, args.cp_size, args.log_interval) == (-0.75, 2, 5)
    assert args.feature is False and args.cache_enabled is True
    args = _parse(
        tmp_path,
        monkeypatch,
        document,
        (
            "--hidden-size",
            "32",
            "--shape",
            "6",
            "4",
            "2",
            "--activation",
            "gelu",
            "--feature",
            "--no-cache",
        ),
    )
    assert (args.hidden_size, args.shape, args.activation) == (32, [6, 4, 2], "gelu")
    assert args.feature is True and args.cache_enabled is False


def test_true_yaml_flags_apply_their_action_constants(tmp_path, monkeypatch):
    args = _parse(
        tmp_path,
        monkeypatch,
        "model: {hidden_size: 8, shape: [1, 2, 3]}\n"
        "training: {feature: true}\ncheckpoint: {no_cache: true}\n",
    )
    assert args.feature is True and args.cache_enabled is False


@pytest.mark.parametrize(
    "document, message",
    [
        ("", "mapping of argument sections"),
        ("[]", "mapping of argument sections"),
        ("unknown: {}", "Unknown YAML sections"),
        ("model: []", "must be a mapping"),
        ("model: {unknown_option: 1}", "Unsupported YAML option"),
        ("model: {hidden_size: 8, hidden_size: 9}", "Duplicate YAML key"),
        ("model: {}\nmodel: {}", "Duplicate YAML key"),
        ("model: {hidden_size: 8}\ntraining: {hidden_size: 9}", "same argument"),
        ("checkpoint: {no_cache: false}\nlogging: {disable_cache: true}", "same argument"),
        ("model: {hidden_size: null}", "scalar values"),
        ("model: {hidden_size: {nested: 8}}", "scalar values"),
        ("model: {shape: [1, {}, 3]}", "scalar values"),
        ("model: {yaml_cfg: nested.yaml}", "Unsupported YAML option"),
        ("training: {feature: 1}", "must be a boolean"),
        ("training: {include: [one, two]}", "unsupported argparse action"),
    ],
)
def test_yaml_schema_errors_are_never_ignored(tmp_path, monkeypatch, capsys, document, message):
    with pytest.raises(SystemExit) as error:
        _parse(tmp_path, monkeypatch, document, ignore_unknown_args=True)
    assert error.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    "document",
    [
        "{}",
        "model: {hidden_size: nope, shape: [1, 2, 3]}",
        "model: {hidden_size: 8, shape: [1, 2, 3], activation: unknown}",
        "model: {hidden_size: 8, shape: [1, 2]}",
        "model: {hidden_size: 8, shape: 3}",
        "model: {hidden_size: [8], shape: [1, 2, 3]}",
    ],
)
def test_yaml_values_keep_required_type_choice_and_arity_checks(tmp_path, monkeypatch, document):
    with pytest.raises(SystemExit) as error:
        _parse(tmp_path, monkeypatch, document)
    assert error.value.code == 2


def test_help_does_not_open_missing_yaml_or_require_model_options(tmp_path, monkeypatch):
    missing = str(tmp_path / "missing.yaml")
    with pytest.raises(SystemExit) as help_exit:
        _parse(tmp_path, monkeypatch, cli=("--yaml-cfg", missing, "--help"))
    assert help_exit.value.code == 0
    with pytest.raises(SystemExit) as load_exit:
        _parse(tmp_path, monkeypatch, cli=("--yaml-cfg", missing))
    assert load_exit.value.code == 2
