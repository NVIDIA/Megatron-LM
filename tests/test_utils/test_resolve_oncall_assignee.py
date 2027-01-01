# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import pytest
import yaml

from tests.test_utils.python_scripts import resolve_oncall_assignee as resolver


def test_default_assignee_needs_no_schedule_or_github_lookup(tmp_path, monkeypatch, capsys):
    config = tmp_path / "cerno.yml"
    config.write_text(
        "modules:\n  megatron_lm:\n    linear_default_assignee: ' triage@nvidia.com '\n"
    )
    monkeypatch.setenv("CERNO_CONFIG", str(tmp_path / "unused.yml"))
    monkeypatch.setattr(resolver, "get_user_email", lambda _: pytest.fail("unexpected lookup"))

    assert (
        resolver.main(["--config", str(config), "--schedule-file", str(tmp_path / "missing")]) == 0
    )
    assert capsys.readouterr().out == "triage@nvidia.com\n"


@pytest.mark.parametrize(
    "settings", [{}, {"linear_default_assignee": "  "}, {"linear_default_assignee": None}]
)
def test_unset_assignee_uses_rotation(tmp_path, monkeypatch, capsys, settings):
    config = tmp_path / "cerno.yml"
    config.write_text(yaml.safe_dump({"modules": {"megatron_lm": settings}}))
    monkeypatch.setenv("CERNO_CONFIG", str(config))
    schedule = tmp_path / "schedule.json"
    schedule.write_text('[{"user":"current"}, {"user":"next"}]')
    monkeypatch.setattr(resolver, "get_user_email", lambda login: f"{login}@nvidia.com")

    assert resolver.main(["--schedule-file", str(schedule)]) == 0
    assert capsys.readouterr().out == "current@nvidia.com\n"


@pytest.mark.parametrize("invalid", ["owner@example.org", "first second@nvidia.com", False])
def test_invalid_default_assignee_fails_without_fallback(tmp_path, capsys, invalid):
    config = tmp_path / "cerno.yml"
    config.write_text(
        yaml.safe_dump({"modules": {"megatron_lm": {"linear_default_assignee": invalid}}})
    )

    assert (
        resolver.main(["--config", str(config), "--schedule-file", str(tmp_path / "missing")]) == 1
    )
    captured = capsys.readouterr()
    assert "linear_default_assignee" in captured.err
    assert captured.out == ""
