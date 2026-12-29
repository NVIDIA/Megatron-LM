# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parents[2]
SCRIPT_PATH = ROOT / "tests/unit_tests/testmon_mandatory.py"
CONFIG_PATH = ROOT / "tests/unit_tests/testmon_mandatory_tests.yaml"

for name, filename in (
    ("find_test_cases", "find_test_cases.py"),
    ("testmon_cache", "testmon_cache.py"),
    ("testmon_mandatory", "testmon_mandatory.py"),
):
    spec = importlib.util.spec_from_file_location(name, SCRIPT_PATH.with_name(filename))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
mandatory = sys.modules["testmon_mandatory"]

MAPPINGS = [
    {
        "source_dirs": ["megatron/core/foo", "megatron/core/bar/*.py"],
        "test_buckets": {
            "dgx_h100": ["tests/unit_tests/foo/**/*.py", "tests/unit_tests/test_bar.py"],
            "dgx_gb200": ["tests/unit_tests/test_bar.py"],
        },
    },
    {"source_dirs": ["megatron/core/baz"], "test_buckets": {"dgx_h100": ["tests/unit_tests/baz"]}},
]


@pytest.fixture
def project(tmp_path, monkeypatch):
    for relative in (
        "tests/unit_tests/foo/test_a.py",
        "tests/unit_tests/foo/nested/test_b.py",
        "tests/unit_tests/foo/conftest.py",
        "tests/unit_tests/foo/helpers.py",
        "tests/unit_tests/baz/test_a.py",
        "tests/unit_tests/baz/nested/test_b.py",
        "tests/unit_tests/baz/conftest.py",
        "tests/unit_tests/baz/helpers.py",
        "tests/unit_tests/test_bar.py",
        "tests/unit_tests/test_other.py",
    ):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("def test_case():\n    assert True\n")
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"mappings": MAPPINGS}))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_repository_config_is_valid():
    mappings = mandatory.load_mappings(CONFIG_PATH)
    assert mappings
    for mapping in mappings:
        for source in mapping["source_dirs"]:
            assert (ROOT / source).exists(), source
        for patterns in mapping["test_buckets"].values():
            for pattern in patterns:
                base = pattern.split("/**")[0].rsplit("/", 1)[0] if "*" in pattern else pattern
                assert (ROOT / base).exists(), pattern


@pytest.mark.parametrize(
    "source,required",
    [
        (
            "megatron/core/fusions/fused_gated_norm.py",
            "tests/unit_tests/ssm/test_gdn_gated_output_norm_fusion.py",
        ),
        (
            "megatron/core/fusions/fused_gated_norm.py",
            "tests/unit_tests/ssm/test_gdn_gated_output_norm_distributed.py",
        ),
        (
            "megatron/core/transformer/experimental_attention_variant/cp_balanced_indexer.py",
            "tests/unit_tests/transformer/experimental_attention_variant/test_dsv4_hybrid_attention_cp_cuda_graph.py",
        ),
        (
            "megatron/core/optimizer/emerging_optimizers.py",
            "tests/unit_tests/optimizer/test_muon_qkv_split.py",
        ),
        (
            "megatron/core/fusions/fused_mrope.py",
            "examples/multimodal_dev/tests/test_vision_rope_fusion.py",
        ),
    ],
)
def test_dev_integration_mappings_are_targeted(source, required):
    mappings = mandatory.load_mappings(CONFIG_PATH)
    _, patterns = mandatory.triggered_patterns(mappings, [source], "dgx_h100")
    assert required in patterns
    assert "tests/unit_tests/**/*.py" not in patterns
    assert mandatory.triggered_patterns(mappings, ["docs/unrelated.md"], "dgx_h100") == ([], [])


def test_mrope_mapping_does_not_cross_bucket_boundaries(monkeypatch):
    monkeypatch.chdir(ROOT)
    _, patterns = mandatory.triggered_patterns(
        mandatory.load_mappings(CONFIG_PATH), ["megatron/core/fusions/fused_mrope.py"], "dgx_h100"
    )
    files = mandatory.mandatory_files(patterns, "examples/multimodal_dev/tests/**/*.py", set())
    assert files == [
        "examples/multimodal_dev/tests/test_mrope_parity.py",
        "examples/multimodal_dev/tests/test_vision_rope_fusion.py",
    ]


def test_repository_gb200_mapping_respects_recipe_and_marker_filtering(monkeypatch, capsys):
    monkeypatch.chdir(ROOT)
    recipe = yaml.safe_load((ROOT / "tests/test_utils/recipes/gb200/unit-tests.yaml").read_text())
    buckets = [case for product in recipe["products"] for case in product["test_case"]]
    bucket = "tests/unit_tests/distributed/mfsdp_v2/**/*.py"
    assert bucket in buckets
    finder = sys.modules["find_test_cases"]
    monkeypatch.setattr(finder, "get_test_cases", lambda _: buckets)
    monkeypatch.setattr(sys, "argv", ["find_test_cases.py", bucket, "gb200"])
    finder.main()
    ignored = {line.removeprefix("--ignore=") for line in capsys.readouterr().out.splitlines()}

    _, patterns = mandatory.triggered_patterns(
        mandatory.load_mappings(CONFIG_PATH),
        ["megatron/core/distributed/fsdp/src/megatron_fsdp/experimental/__init__.py"],
        "dgx_gb200",
    )
    assert mandatory.mandatory_files(patterns, bucket, ignored) == [
        "tests/unit_tests/distributed/mfsdp_v2/test_gradient_accumulation.py",
        "tests/unit_tests/distributed/mfsdp_v2/test_mcore_dense.py",
        "tests/unit_tests/distributed/mfsdp_v2/test_mcore_moe.py",
        "tests/unit_tests/distributed/mfsdp_v2/test_quantization.py",
        "tests/unit_tests/distributed/mfsdp_v2/test_quantized_dbuffer.py",
    ]


@pytest.mark.parametrize("platform", ["h100", "gb200"])
def test_bridge_flops_mapping_survives_platform_filtering(platform, monkeypatch, capsys):
    monkeypatch.chdir(ROOT)
    recipe = yaml.safe_load(
        (ROOT / f"tests/test_utils/recipes/{platform}/unit-tests.yaml").read_text()
    )
    buckets = [case for product in recipe["products"] for case in product["test_case"]]
    bucket = "tests/unit_tests/**/*.py"
    assert bucket in buckets
    finder = sys.modules["find_test_cases"]
    monkeypatch.setattr(finder, "get_test_cases", lambda _: buckets)
    monkeypatch.setattr(sys, "argv", ["find_test_cases.py", bucket, platform])
    finder.main()
    ignored = {line.removeprefix("--ignore=") for line in capsys.readouterr().out.splitlines()}
    _, patterns = mandatory.triggered_patterns(
        mandatory.load_mappings(CONFIG_PATH),
        ["megatron/bridge/models/kimi/modeling_kimi_k3/layers.py"],
        f"dgx_{platform}",
    )
    assert "tests/unit_tests/bridge/test_layer_flops.py" in mandatory.mandatory_files(
        patterns, bucket, ignored
    )


@pytest.mark.parametrize(
    "document",
    [
        "[]",
        "mappings: {}",
        "mappings: [{source_dirs: [a]}]",
        "mappings: [{source_dirs: a, test_buckets: {dgx_h100: [t]}}]",
        "mappings: [{source_dirs: [a], test_buckets: {dgx_unknown: [t]}}]",
        "mappings: [{source_dirs: [a], test_buckets: {dgx_h100: t}}]",
        "mappings: [{source_dirs: [''], test_buckets: {dgx_h100: [t]}}]",
    ],
)
def test_invalid_config_is_rejected(tmp_path, document):
    config = tmp_path / "config.yaml"
    config.write_text(document)
    with pytest.raises(ValueError):
        mandatory.load_mappings(config)


@pytest.mark.parametrize(
    ("changed", "platform", "expected_sources", "expected_patterns"),
    [
        ([], "dgx_h100", [], []),
        (["megatron/core/foobar/x.py"], "dgx_h100", [], []),
        (["megatron/core/other.py", "docs/a.md"], "dgx_h100", [], []),
        (
            ["megatron/core/foo/x.py"],
            "dgx_h100",
            ["megatron/core/foo"],
            ["tests/unit_tests/foo/**/*.py", "tests/unit_tests/test_bar.py"],
        ),
        (
            ["megatron/core/foo"],
            "dgx_h100",
            ["megatron/core/foo"],
            MAPPINGS[0]["test_buckets"]["dgx_h100"],
        ),
        (
            ["megatron/core/bar/x.py"],
            "dgx_gb200",
            ["megatron/core/bar/*.py"],
            ["tests/unit_tests/test_bar.py"],
        ),
        # Glob entries use fnmatch semantics, where `*` also spans directories.
        (
            ["megatron/core/bar/sub/x.py"],
            "dgx_gb200",
            ["megatron/core/bar/*.py"],
            ["tests/unit_tests/test_bar.py"],
        ),
        (["megatron/core/baz/x.py"], "dgx_gb200", [], []),
        (
            ["megatron/core/baz/x.py", "megatron/core/foo/y.py"],
            "dgx_h100",
            ["megatron/core/foo", "megatron/core/baz"],
            [
                "tests/unit_tests/foo/**/*.py",
                "tests/unit_tests/test_bar.py",
                "tests/unit_tests/baz",
            ],
        ),
    ],
)
def test_triggered_patterns(changed, platform, expected_sources, expected_patterns):
    assert mandatory.triggered_patterns(MAPPINGS, changed, platform) == (
        expected_sources,
        expected_patterns,
    )


def test_mandatory_files_are_restricted_to_the_bucket_and_test_modules(project):
    patterns = ["tests/unit_tests/foo/**/*.py", "tests/unit_tests/test_bar.py"]
    assert mandatory.mandatory_files(patterns, "tests/unit_tests/foo/**/*.py", set()) == [
        "tests/unit_tests/foo/nested/test_b.py",
        "tests/unit_tests/foo/test_a.py",
    ]
    assert mandatory.mandatory_files(patterns, "tests/unit_tests/**/*.py", set()) == [
        "tests/unit_tests/foo/nested/test_b.py",
        "tests/unit_tests/foo/test_a.py",
        "tests/unit_tests/test_bar.py",
    ]
    ignored = {"tests/unit_tests/foo/test_a.py", "tests/unit_tests/foo/nested/test_b.py"}
    assert mandatory.mandatory_files(patterns, "tests/unit_tests/**/*.py", ignored) == [
        "tests/unit_tests/test_bar.py"
    ]
    assert mandatory.mandatory_files(patterns, "tests/unit_tests/test_other.py", set()) == []


@pytest.mark.parametrize("directory", ["tests/unit_tests/baz", "tests/unit_tests/baz/"])
def test_mandatory_directory_mapping_expands_recursively(project, directory):
    bucket = "tests/unit_tests/baz/**/*.py"
    assert mandatory.mandatory_files([directory], bucket, set()) == [
        "tests/unit_tests/baz/nested/test_b.py",
        "tests/unit_tests/baz/test_a.py",
    ]
    assert mandatory.mandatory_files([directory], bucket, {"tests/unit_tests/baz/test_a.py"}) == [
        "tests/unit_tests/baz/nested/test_b.py"
    ]
    assert mandatory.mandatory_files([directory], "tests/unit_tests/foo/**/*.py", set()) == []


def test_merge_selection_replaces_node_ids_of_mandatory_files(tmp_path):
    selection = tmp_path / "selected-tests"
    selection.write_text(
        "tests/unit_tests/foo/test_a.py::test_case\n"
        "tests/unit_tests/test_other.py::TestOther::test_case[x]\n"
        "\n"
    )
    merged = mandatory.merge_selection(selection, ["tests/unit_tests/foo/test_a.py"])
    expected = [
        "tests/unit_tests/foo/test_a.py",
        "tests/unit_tests/test_other.py::TestOther::test_case[x]",
    ]
    assert merged == expected
    assert selection.read_text().splitlines() == expected


def test_merge_selection_preserves_collection_order(tmp_path):
    selection = tmp_path / "selected-tests"
    initial = [
        "tests/unit_tests/test_zeta.py::TestZ::test_second",
        "tests/unit_tests/foo/test_mid.py::test_b single_rank",
        "tests/unit_tests/test_alpha.py::test_only single_rank",
        "tests/unit_tests/foo/test_mid.py::test_a",
        "tests/unit_tests/test_zeta.py::TestZ::test_first",
    ]
    selection.write_text("".join(f"{nodeid}\n" for nodeid in initial))

    assert mandatory.merge_selection(selection, []) == initial
    assert selection.read_text().splitlines() == initial

    merged = mandatory.merge_selection(
        selection,
        [
            "tests/unit_tests/foo/test_mid.py",
            "tests/unit_tests/bar/test_unselected_b.py",
            "tests/unit_tests/bar/test_unselected_a.py",
        ],
    )
    expected = [
        "tests/unit_tests/test_zeta.py::TestZ::test_second",
        "tests/unit_tests/foo/test_mid.py",
        "tests/unit_tests/test_alpha.py::test_only single_rank",
        "tests/unit_tests/test_zeta.py::TestZ::test_first",
        "tests/unit_tests/bar/test_unselected_b.py",
        "tests/unit_tests/bar/test_unselected_a.py",
    ]
    assert merged == expected
    assert selection.read_text().splitlines() == expected


def _invoke(project, changed, bucket, platform="dgx_h100", *extra):
    work = project / "work"
    work.mkdir(exist_ok=True)
    (project / "changed-files").write_text("".join(f"{path}\n" for path in changed))
    selection = work / "selected-tests"
    selection.write_text("tests/unit_tests/foo/test_a.py::test_case\n")
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--config",
            str(project / "config.yaml"),
            "--changed-files",
            str(project / "changed-files"),
            "--bucket",
            bucket,
            "--platform",
            platform,
            "--selection",
            str(selection),
            *extra,
        ],
        cwd=project,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        text=True,
        capture_output=True,
        timeout=30,
    )
    return result, selection, work / "mandatory-tests"


def test_cli_adds_mandatory_files_and_records_them(project):
    result, selection, record = _invoke(
        project,
        ["megatron/core/foo/x.py"],
        "tests/unit_tests/**/*.py",
        "dgx_h100",
        "--ignore=tests/unit_tests/foo/nested/test_b.py",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "changed megatron/core/foo; added 2 file(s)" in result.stdout
    expected = ["tests/unit_tests/foo/test_a.py", "tests/unit_tests/test_bar.py"]
    assert selection.read_text().splitlines() == expected
    assert record.read_text().splitlines() == expected


def test_cli_keeps_selection_when_nothing_mapped_changed(project):
    result, selection, record = _invoke(
        project, ["megatron/core/other.py"], "tests/unit_tests/**/*.py"
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "no mapped source changes" in result.stdout
    assert selection.read_text().splitlines() == ["tests/unit_tests/foo/test_a.py::test_case"]
    assert record.read_text() == ""


def test_cli_accepts_a_platform_added_to_the_registry(project, monkeypatch):
    scripts = project / "scripts"
    scripts.mkdir()
    for filename in ("testmon_mandatory.py", "find_test_cases.py", "testmon_cache.py"):
        shutil.copyfile(SCRIPT_PATH.with_name(filename), scripts / filename)
    cache_script = scripts / "testmon_cache.py"
    cache_script.write_text(
        cache_script.read_text() + '\nPLATFORMS["dgx_gb300"] = {"cloud": "gb300-test", '
        '"recipe": "tests/test_utils/recipes/gb300/unit-tests.yaml"}\n'
    )
    config = project / "config.yaml"
    mappings = yaml.safe_load(config.read_text())
    mappings["mappings"][0]["test_buckets"]["dgx_gb300"] = ["tests/unit_tests/foo/test_a.py"]
    config.write_text(yaml.safe_dump(mappings))
    monkeypatch.setattr(sys.modules[__name__], "SCRIPT_PATH", scripts / "testmon_mandatory.py")

    result, selection, record = _invoke(
        project, ["megatron/core/foo/x.py"], "tests/unit_tests/**/*.py", "dgx_gb300"
    )
    assert result.returncode == 0, result.stderr
    assert selection.read_text().splitlines() == ["tests/unit_tests/foo/test_a.py"]
    assert record.read_text().splitlines() == ["tests/unit_tests/foo/test_a.py"]


def test_cli_fails_without_changed_files_or_with_invalid_config(project):
    result, _, _ = _invoke(project, [], "tests/unit_tests/**/*.py")
    assert result.returncode == 0
    (project / "changed-files").unlink()
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--changed-files",
            str(project / "changed-files"),
            "--bucket",
            "tests/unit_tests/**/*.py",
            "--platform",
            "dgx_h100",
            "--selection",
            str(project / "work/selected-tests"),
        ],
        cwd=project,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 2
    assert "Testmon mandatory tests:" in result.stderr
    assert "Traceback" not in result.stderr


def test_runner_applies_mandatory_tests_in_enforce_path():
    runner = (ROOT / "tests/unit_tests/run_ci_test.sh").read_text()
    enforce = runner.split("run_enforced_tests() {", 1)[1].split("\n}\n", 1)[0]
    assert enforce.count("apply_mandatory_tests") == 2
    assert enforce.index("merge_rank_selections prod") < enforce.index("apply_mandatory_tests prod")
    assert "tests/unit_tests/testmon_mandatory.py" in runner
    assert '--platform "dgx_$PLATFORM"' in runner
    action = (ROOT / ".github/actions/action.yml").read_text()
    assert "assets_dir/testmon/changed-files" in action
