# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
import dataclasses
from functools import partial
from types import SimpleNamespace
from typing import Protocol

import pytest

from megatron.core.transformer.spec_utils import (
    ModuleSpec,
    build_module,
    get_submodules,
    import_module,
)

pytestmark = pytest.mark.single_rank


def dummy_method(x: int, y: str) -> dict:
    return {"x": x, "y": y}


class ExampleA:
    def __init__(self, x: int, y: str):
        self.x = x
        self.y = y


class TestBuildModule:
    """Unit tests for `build_module` function."""

    def test_build_module_from_function(self):
        """Test building module from a FunctionType."""

        assert build_module(dummy_method) == dummy_method
        assert build_module(ModuleSpec(module=dummy_method)) == dummy_method

    def test_build_module_from_type(self):
        """Test building module from a type."""

        class Empty:
            pass

        assert isinstance(build_module(Empty), Empty)
        assert isinstance(build_module(ModuleSpec(module=Empty)), Empty)

    def test_build_module_by_import(self):
        """Test building module by importing from a string."""
        assert (
            type(
                build_module(
                    ModuleSpec(module=('megatron.core.transformer.identity_op', 'IdentityOp'))
                )
            ).__name__
            == 'IdentityOp'
        )

    def test_build_module_with_params(self):
        """Test building module with parameters."""

        build_time = build_module(ExampleA, 1, 'abc')
        assert isinstance(build_time, ExampleA)
        assert build_time.x == 1
        assert build_time.y == 'abc'

        by_spec = build_module(ModuleSpec(module=ExampleA, params={'x': 2, 'y': 'def'}))
        assert isinstance(by_spec, ExampleA)
        assert by_spec.x == 2
        assert by_spec.y == 'def'

        mixed = build_module(ModuleSpec(module=ExampleA, params={'y': 'ghi'}), 3)
        assert isinstance(mixed, ExampleA)
        assert mixed.x == 3
        assert mixed.y == 'ghi'

    def test_build_hook_wraps_resolved_constructor(self):
        def hook(constructor, *args, **kwargs):
            assert constructor is dict
            return constructor(*args, **kwargs) | {"hook_called": True}

        spec = ModuleSpec(("builtins", "dict"), params={"x": 1}, submodules=(), build_hook=hook)
        assert spec({"y": 2}, z=3) == {
            "x": 1,
            "y": 2,
            "z": 3,
            "submodules": (),
            "hook_called": True,
        }

    def test_build_module_by_call(self):
        """Test building module by calling a ModuleSpec instance."""

        by_spec = ModuleSpec(module=ExampleA, params={'x': 2, 'y': 'def'})()
        assert isinstance(by_spec, ExampleA)
        assert by_spec.x == 2
        assert by_spec.y == 'def'

        mixed = ModuleSpec(module=ExampleA, params={'y': 'ghi'})(3)
        assert isinstance(mixed, ExampleA)
        assert mixed.x == 3
        assert mixed.y == 'ghi'


class TestImportModule:
    """Unit tests for dynamic spec imports."""

    def test_missing_module_raises(self):
        with pytest.raises(
            ImportError, match="Could not import module 'megatron.core.models.does_not_exist'"
        ):
            import_module(('megatron.core.models.does_not_exist', 'missing_spec'))

    def test_missing_spec_raises(self):
        with pytest.raises(
            ImportError,
            match=(
                "Could not find spec 'does_not_exist' in module "
                "'megatron.core.transformer.identity_op'"
            ),
        ):
            import_module(('megatron.core.transformer.identity_op', 'does_not_exist'))


class OtherChild:
    def __init__(self, x: int):
        self.x = x


class ABuilder(Protocol):
    def __call__(self, x: int) -> ExampleA: ...


@dataclasses.dataclass
class BSubmodules:
    x: ModuleSpec | type
    y: ABuilder


class ExampleB:
    def __init__(self, submodules: BSubmodules, z: int):
        self.x = build_module(submodules.x, x=10)
        self.y = submodules.y(x=10)
        self.z = z


class TestGetSubmodules:
    """Test that the getter utilities work as expected."""

    def test_get_submodules_missing(self):
        """Test getting submodules from a spec without one."""
        with pytest.raises(ValueError):
            get_submodules(dummy_method)
        with pytest.raises(ValueError):
            get_submodules(ExampleA)
        with pytest.raises(KeyError):
            get_submodules(partial(ExampleA, x=1, y='test'))

    def test_get_submodules_module_spec(self):
        """Test getting submodules from a spec."""
        assert get_submodules(ModuleSpec(module=dummy_method)) is None
        assert get_submodules(ModuleSpec(module=ExampleA)) is None
        submodules = BSubmodules(x=OtherChild, y=partial(ExampleA, y='test'))
        assert (
            get_submodules(ModuleSpec(module=ExampleB, submodules=submodules, params={'z': 123}))
            == submodules
        )

    def test_get_submodules_partial(self):
        """Test getting submodules from a use of partial."""
        submodules = BSubmodules(x=OtherChild, y=partial(ExampleA, y='test'))
        assert get_submodules(partial(ExampleB, submodules=submodules, z=123)) == submodules


def test_residual_fusion_links_adjacent_branches():
    """Each boundary gets its own handoff, including branches within a layer."""
    from megatron.core.transformer.residual_connection import apply_residual_fusion_specs

    @dataclasses.dataclass
    class Branches:
        read: type = object
        write: type = object
        mlp_read: type = object
        mlp_write: type = object

        def with_residual_fusion(self, layer_number, *, has_incoming, has_outgoing):
            return self, [
                (("read", SimpleNamespace), ("write", SimpleNamespace)),
                (("mlp_read", SimpleNamespace), ("mlp_write", SimpleNamespace)),
            ]

    layer = ModuleSpec(ExampleA, submodules=Branches())
    stack = ModuleSpec(ExampleB, submodules=BSubmodules(layer, ExampleA))
    spec = apply_residual_fusion_specs(stack, 2, layer_offset=4)
    resolve = spec.submodules.x.params["residual_fusion"]
    first, last = resolve(5), resolve(6)
    assert first.read is last.mlp_write is object
    assert first.mlp_write().handoff is last.read().handoff
    for branch in (first, last):
        assert branch.write().handoff is branch.mlp_read().handoff
    assert len({first.write().handoff, first.mlp_write().handoff, last.write().handoff}) == 3
