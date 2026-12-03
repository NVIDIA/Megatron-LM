# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Match physical packed document boundaries across static and dynamic CP."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import pretrain_gpt
from megatron.core.datasets.utils import packed_document_padding_divisor
from megatron.training.arguments import parse_args
from megatron.training.datasets.varlen_dataset import MockVarlenDataset, VarlenDataset


@pytest.mark.parametrize("dataset_type", [MockVarlenDataset, VarlenDataset])
def test_static_cp_can_reproduce_dynamic_cp_document_padding(monkeypatch, dataset_type):
    tokenizer = SimpleNamespace(eod=0, pad=0, vocab_size=128, tokenize=lambda _: range(1, 34))

    def get_sample(dynamic, requested):
        argv = ["train", "--mock-data", "--use-varlen-dataset"]
        if requested:
            argv.extend(["--packed-document-padding-multiple", str(requested)])
        monkeypatch.setattr(sys, "argv", argv)
        args = parse_args()
        args.seq_length = 64
        args.context_parallel_size = 2
        args.tensor_model_parallel_size = 1
        args.dynamic_context_parallel = dynamic
        args.data_parallel_size = 4
        args.create_attention_mask_in_dataloader = False
        cfg = pretrain_gpt.core_gpt_dataset_config_from_args(args, tokenizer=tokenizer)
        ds = dataset_type.__new__(dataset_type)
        ds.config, ds.indices = cfg, np.array([0])
        ds.dataset = [np.arange(1, 34)] if dataset_type is MockVarlenDataset else ["doc"]
        return ds[0]

    original = get_sample(True, None)
    fixed = get_sample(False, 16)
    assert original.keys() == fixed.keys()
    for key in fixed:
        torch.testing.assert_close(fixed[key], original[key], rtol=0, atol=0)
    assert fixed["padded_seq_len"].item() == 48
    assert get_sample(False, None)["padded_seq_len"].item() == 36


def test_packed_document_alignment_preserves_parallel_layout():
    assert packed_document_padding_divisor(4, 2, None, 12) == 48
    with pytest.raises(ValueError, match="positive"):
        packed_document_padding_divisor(1, 1, None, 0)
