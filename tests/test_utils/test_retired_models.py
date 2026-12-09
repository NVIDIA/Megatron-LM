# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from tests.test_utils.python_scripts.generate_jet_trigger_job import drop_retired_models


def _workload(model: str, test_case: str) -> dict:
    return {"spec": {"model": model, "test_case": test_case}}


WORKLOADS = [
    _workload("bert", "bert_release"),
    _workload("t5", "t5_release"),
    _workload("gpt", "gpt3_15b_8t_release"),
    _workload("mixtral", "mixtral_8x22b_tp2pp8ep8vpp1_release"),
]


def test_all_test_cases_skip_retired_models():
    kept = drop_retired_models(WORKLOADS, "all")

    assert [workload["spec"]["test_case"] for workload in kept] == [
        "gpt3_15b_8t_release",
        "mixtral_8x22b_tp2pp8ep8vpp1_release",
    ]


def test_named_test_case_still_runs_a_retired_model():
    selected = [_workload("bert", "bert_release")]

    assert drop_retired_models(selected, "bert_release") == selected
