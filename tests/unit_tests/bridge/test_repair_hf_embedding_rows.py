# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

SCRIPT = (
    Path(__file__).resolve().parents[3] / "examples/bridge/conversion/repair_hf_embedding_rows.py"
)
INPUT = "backbone.embeddings.weight"
OUTPUT = "lm_head.weight"


def write_checkpoint(directory, *, sharded=False, damaged_output=False):
    directory.mkdir()
    input_weight = torch.tensor([[0, 0], [1e-6, 0], [3, 4], [-3, 4]], dtype=torch.bfloat16)
    output_weight = torch.tensor([[0, 2], [3, 4], [0, -1], [6, 8]], dtype=torch.bfloat16)
    if damaged_output:
        output_weight[1].zero_()
    unrelated = torch.tensor([7, -9], dtype=torch.bfloat16)
    input_file = "model-00001-of-00002.safetensors" if sharded else "model.safetensors"
    tensor_map = {INPUT: input_weight, "norm.weight": unrelated}
    if sharded:
        output_file = "model-00002-of-00002.safetensors"
        save_file({OUTPUT: output_weight}, directory / output_file)
        index = {"weight_map": {INPUT: input_file, "norm.weight": input_file, OUTPUT: output_file}}
        (directory / "model.safetensors.index.json").write_text(json.dumps(index))
    else:
        output_file = input_file
        tensor_map[OUTPUT] = output_weight
    save_file(tensor_map, directory / input_file, metadata={"format": "pt"})
    (directory / "config.json").write_text('{"tie_word_embeddings": false}')
    return input_file, output_file


def invoke(source, *options):
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--input-hf-path", str(source), *map(str, options)],
        text=True,
        capture_output=True,
    )


@pytest.mark.parametrize("sharded", [False, True])
def test_repair_preserves_other_tensors_and_records_changed_rows(tmp_path, sharded):
    source = tmp_path / "original"
    output = tmp_path / "repaired"
    input_file, output_file = write_checkpoint(source, sharded=sharded)
    original_bytes = {f.name: f.read_bytes() for f in source.iterdir()}

    result = invoke(source, "--min-norm", "1e-4", "--max-rows", "2", "--output-hf-path", output)
    assert result.returncode == 0, result.stderr
    assert {f.name: f.read_bytes() for f in source.iterdir()} == original_bytes
    original = load_file(source / input_file)
    repaired = load_file(output / input_file)
    expected = torch.tensor([[0, 5], [3, 4], [3, 4], [-3, 4]], dtype=torch.bfloat16)
    assert torch.equal(repaired[INPUT], expected)
    assert repaired[INPUT].dtype == expected.dtype
    assert torch.equal(repaired["norm.weight"], original["norm.weight"])
    assert torch.equal(
        load_file(output / output_file)[OUTPUT], load_file(source / output_file)[OUTPUT]
    )
    with safe_open(output / input_file, framework="pt") as handle:
        assert handle.metadata() == {"format": "pt"}
    if sharded:
        assert (output / output_file).read_bytes() == original_bytes[output_file]
        assert (output / "model.safetensors.index.json").read_bytes() == original_bytes[
            "model.safetensors.index.json"
        ]
    manifest = json.loads((output / "embedding_row_repair_manifest.json").read_text())
    assert manifest["repaired_row_ids"] == [0, 1]
    assert manifest["target_norm"] == 5.0
    assert manifest["input_shard_filename"] == input_file
    assert (output / "config.json").read_bytes() == original_bytes["config.json"]


def test_dry_run_and_row_limit_leave_output_uncreated(tmp_path):
    source = tmp_path / "original"
    write_checkpoint(source, sharded=True)
    output = tmp_path / "repaired"
    dry_run = invoke(source, "--dry-run", "--output-hf-path", output)
    assert dry_run.returncode == 0, dry_run.stderr
    assert not output.exists()
    limited = invoke(source, "--max-rows", "1", "--output-hf-path", output)
    assert limited.returncode != 0
    assert "configured max_rows=1" in limited.stderr
    assert not output.exists()


def test_unusable_reference_row_prevents_writing(tmp_path):
    source = tmp_path / "original"
    write_checkpoint(source, damaged_output=True)
    output = tmp_path / "repaired"
    result = invoke(source, "--output-hf-path", output)
    assert result.returncode != 0
    assert "corresponding output rows are also damaged" in result.stderr
    assert not output.exists()
