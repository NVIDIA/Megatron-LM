# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import importlib.util
from pathlib import Path

import pytest

MMMU_UTILS_PATH = (
    Path(__file__).resolve().parents[2] / "examples" / "multimodal" / "evaluation" / "mmmu_utils.py"
)
_spec = importlib.util.spec_from_file_location("mmmu_utils", MMMU_UTILS_PATH)
mmmu_utils = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mmmu_utils)

CONFIG = {
    "multi_choice_example_format": "{}\n{}",
    "short_ans_example_format": "{}",
    "task_instructions": "",
}


def _sample(options):
    return {
        "id": "validation_Art_1",
        "question": "Which one?",
        "question_type": "multiple-choice",
        "answer": "B",
        "options": options,
    }


def test_construct_prompt_parses_options_literal():
    res = mmmu_utils.construct_prompt(_sample("['cat', 'dog', 'bird']"), CONFIG)
    assert res["index2ans"] == {"A": "cat", "B": "dog", "C": "bird"}
    assert res["gt_content"] == "dog"


def test_construct_prompt_does_not_execute_options(tmp_path):
    marker = tmp_path / "pwned"
    payload = f"__import__('pathlib').Path({str(marker)!r}).write_text('x')"
    with pytest.raises(ValueError):
        mmmu_utils.construct_prompt(_sample(payload), CONFIG)
    assert not marker.exists()


@pytest.mark.parametrize("options", ["{'a': 1}", "[1, 2]", "'just a string'"])
def test_construct_prompt_rejects_non_string_list_options(options):
    with pytest.raises(ValueError):
        mmmu_utils.construct_prompt(_sample(options), CONFIG)
