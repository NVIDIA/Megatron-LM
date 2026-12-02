"""Hardware-independent tests for catalog-owned unit-test paths."""

from __future__ import annotations

import dataclasses
import json
import pathlib
import tempfile
import unittest

import flagcicd_contract
import generate_matrix
import resolve_unit_groups as resolver
import unit_group_routing as routing

ROOT = pathlib.Path(__file__).resolve().parents[3]
CONFIGS = ROOT / ".github/configs"
PROJECT = ROOT / ".flagcicd/project.yaml"


def load(name: str) -> routing.PlatformUnit:
    return routing.load_platform(CONFIGS / f"{name}.yml")


class ExecutionPathsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = routing.load_catalog(PROJECT)

    def test_alias_group_contributes_its_test_targets(self) -> None:
        paths = routing.execution_paths(self.catalog, load("cuda"), "core")
        self.assertEqual(
            paths, ("tests/unit_tests/test_*.py", "tests/unit_tests/plugin/framework/")
        )

    def test_unsupported_group_is_dropped_from_the_alias(self) -> None:
        paths = routing.execution_paths(self.catalog, load("musa"), "core")
        self.assertEqual(paths, ("tests/unit_tests/test_*.py",))

    def test_fully_ignored_groups_are_never_part_of_an_execution_group(self) -> None:
        for name in generate_matrix._load_watch_rules(CONFIGS):
            platform = load(name)
            for group_name, group in self.catalog.groups.items():
                if not routing.group_fully_ignored(group, platform):
                    continue
                with self.subTest(platform=name, group=group_name):
                    effective = group.execution_group or group_name
                    executed = " ".join(routing.execution_paths(self.catalog, platform, effective))
                    for path in group.test_targets:
                        self.assertFalse(
                            routing.execution_covers(executed, path),
                            f"{path} still executes on {name}",
                        )

    def test_every_platform_group_resolves_to_a_test_path(self) -> None:
        for name in generate_matrix._load_watch_rules(CONFIGS):
            platform = load(name)
            for group, paths in routing.execution_groups(self.catalog, platform).items():
                with self.subTest(platform=name, group=group):
                    self.assertTrue(paths)

    def test_trigger_paths_are_not_executed(self) -> None:
        for group in self.catalog.groups.values():
            for path in group.paths:
                self.assertFalse(
                    routing.is_test_path(path),
                    f"{group.name} still mixes test code into its trigger paths: {path}",
                )
            self.assertTrue(group.test_targets, group.name)


class IgnoreScopeTests(unittest.TestCase):
    """Ignore entries match directories with containment and normalization."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = routing.load_catalog(PROJECT)

    def _platform(self, ignored_tests: tuple[str, ...]) -> routing.PlatformUnit:
        return routing.PlatformUnit(
            name="temp",
            path=pathlib.Path("temp.yml"),
            data={},
            device_types=("dev",),
            nproc_per_node=1,
            ignored_tests=ignored_tests,
        )

    def test_entry_covers_ignores_trailing_slashes(self) -> None:
        self.assertTrue(
            routing.entry_covers("tests/unit_tests/inference/", "tests/unit_tests/inference")
        )
        self.assertTrue(
            routing.entry_covers("tests/unit_tests/inference", "tests/unit_tests/inference/")
        )

    def test_entry_covers_parent_directories(self) -> None:
        self.assertTrue(
            routing.entry_covers("tests/unit_tests", "tests/unit_tests/models/test_gpt.py")
        )
        self.assertTrue(routing.entry_covers("tests/unit_tests", "tests/unit_tests/test_basic.py"))

    def test_entry_covers_requires_a_directory_boundary(self) -> None:
        # A naive prefix match would wrongly cover sibling directories.
        self.assertFalse(
            routing.entry_covers("tests/unit_tests/models", "tests/unit_tests/models_extra/x.py")
        )
        self.assertFalse(
            routing.entry_covers("tests/unit_tests/inference", "tests/unit_tests/inference_extra/")
        )
        self.assertFalse(routing.entry_covers("tests/one_test.py", "tests/one_test.py.bak"))

    def test_slashless_entry_still_opts_out_the_group(self) -> None:
        inference = self.catalog.groups["inference"]
        platform = self._platform(("tests/unit_tests/inference",))
        self.assertTrue(routing.group_fully_ignored(inference, platform))

    def test_parent_directory_entry_opts_out_every_group_beneath_it(self) -> None:
        inference = self.catalog.groups["inference"]
        core = self.catalog.groups["core"]
        platform = self._platform(("tests/unit_tests",))
        self.assertTrue(routing.group_fully_ignored(inference, platform))
        # core's target is a glob beneath the ignored directory.
        self.assertTrue(routing.group_fully_ignored(core, platform))

    def test_file_level_entry_keeps_the_group_running(self) -> None:
        inference = self.catalog.groups["inference"]
        platform = self._platform(("tests/unit_tests/inference/test_one.py",))
        self.assertFalse(routing.group_fully_ignored(inference, platform))


class ContractSplitTests(unittest.TestCase):
    """The catalog keeps trigger scope and execution scope apart."""

    def _project(self, directory: str, groups: dict) -> pathlib.Path:
        project, _ = flagcicd_contract.load_project(PROJECT)
        project["global"] = {}
        project["levels"] = {"L1": {"required_groups": []}}
        project["stages"] = {"pr": {"selection": "affected", "default_level": "L1"}}
        project["gate_policy"] = {"pr": project["gate_policy"]["pr"]}
        project["test_groups"] = [dict(name=name, **entry) for name, entry in groups.items()]
        path = pathlib.Path(directory) / "project.yaml"
        path.write_text(json.dumps(project))
        return path

    def test_a_test_path_in_paths_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._project(
                directory,
                {
                    "core": {
                        "paths": ["megatron/core/", "tests/unit_tests/"],
                        "test_targets": ["tests/unit_tests/"],
                    }
                },
            )
            with self.assertRaises(ValueError) as raised:
                routing.load_catalog(path)
        self.assertIn("declare it in test_targets", str(raised.exception))

    def test_a_source_path_in_test_targets_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._project(
                directory,
                {"core": {"paths": ["megatron/core/"], "test_targets": ["megatron/core/"]}},
            )
            with self.assertRaises(ValueError) as raised:
                routing.load_catalog(path)
        self.assertIn("is not test code", str(raised.exception))


class ResolverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = routing.load_catalog(PROJECT)
        cls.platform = load("cuda")

    def test_resolves_every_derived_group_in_catalog_order(self) -> None:
        groups = resolver.resolve(self.catalog, self.platform)
        self.assertEqual(
            [group["name"] for group in groups],
            list(routing.execution_groups(self.catalog, self.platform)),
        )
        self.assertTrue(all(group["path"] for group in groups))

    def test_expected_subset_keeps_catalog_order(self) -> None:
        groups = resolver.resolve(self.catalog, self.platform, ["models", "core"])
        self.assertEqual([group["name"] for group in groups], ["core", "models"])

    def test_a_new_catalog_group_needs_no_platform_edit(self) -> None:
        groups = dict(self.catalog.groups)
        groups["brand_new"] = dataclasses.replace(
            self.catalog.groups["models"],
            name="brand_new",
            paths=("megatron/core/models/",),
            test_targets=("tests/unit_tests/brand_new/",),
            depends_on=(),
        )
        catalog = dataclasses.replace(self.catalog, groups=groups)
        resolved = {
            group["name"]: group["path"] for group in resolver.resolve(catalog, self.platform)
        }
        self.assertEqual(resolved["brand_new"], "tests/unit_tests/brand_new/")

    def test_opting_out_only_hides_the_named_group(self) -> None:
        fusions = self.catalog.groups["fusions"]
        platform = dataclasses.replace(
            self.platform, ignored_tests=self.platform.ignored_tests + fusions.test_targets
        )
        resolved = {group["name"] for group in resolver.resolve(self.catalog, platform)}
        self.assertNotIn("fusions", resolved)
        self.assertIn("models", resolved)

    def test_unknown_expected_group_fails_loudly(self) -> None:
        with self.assertRaises(resolver.ResolutionError) as raised:
            resolver.resolve(self.catalog, self.platform, ["not-a-group"])
        self.assertIn("absent from the catalog execution groups", str(raised.exception))

    def test_partial_ignore_keeps_the_group_running(self) -> None:
        # Ignoring one file inside a group's scope leaves the group executable;
        # only listing every test target opts the whole group out.
        platform = dataclasses.replace(
            self.platform,
            ignored_tests=self.platform.ignored_tests
            + ("tests/unit_tests/models/test_gpt_model.py",),
        )
        resolved = {group["name"] for group in resolver.resolve(self.catalog, platform)}
        self.assertIn("models", resolved)


if __name__ == "__main__":
    unittest.main()
