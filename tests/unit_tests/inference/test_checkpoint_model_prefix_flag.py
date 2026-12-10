# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""--checkpoint-model-prefix selects the checkpoint key prefix the inference loader maps."""

from argparse import ArgumentParser

from megatron.inference.utils import _get_checkpoint_model_modifier, add_inference_args


def test_checkpoint_model_prefix_defaults_to_no_prefix():
    args = add_inference_args(ArgumentParser()).parse_args([])
    assert args.checkpoint_model_prefix == ""
    assert _get_checkpoint_model_modifier(args, []) is None


def test_checkpoint_model_prefix_flag_enables_the_prefix_mapping():
    args = add_inference_args(ArgumentParser()).parse_args(
        ["--checkpoint-model-prefix", "language_model."]
    )
    assert args.checkpoint_model_prefix == "language_model."
    assert callable(_get_checkpoint_model_modifier(args, []))
