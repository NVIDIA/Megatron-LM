# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Ergo registers in ``megatron.bridge.models`` from the Transformers version that ships it.

Only ``ErgoBridge`` needs that version; the config, builder and modules import at any version.
"""

import importlib
import importlib.metadata
import sys

import pytest

from tests.unit_tests.bridge.ergo import ergo_testing as et

pytestmark = [pytest.mark.single_rank]

ERGO_ARCHITECTURE = "ErgoForCausalLM"
ERGO_PACKAGE = "megatron.bridge.models.ergo"
REGISTRY = "megatron.bridge.models"


def _drop_ergo_modules(monkeypatch) -> None:
    """Unimport the Ergo package for this test; the monkeypatch restores it."""
    for name in [n for n in sys.modules if n.split(".")[:4] == ERGO_PACKAGE.split(".")]:
        monkeypatch.delitem(sys.modules, name)


def _import_registry(monkeypatch, version: str, drop_ergo: bool):
    """Import a fresh ``megatron.bridge.models`` under ``transformers.__version__ = version``.

    With ``drop_ergo``, the Ergo package starts unimported.
    """
    import transformers

    import megatron.bridge

    importlib.import_module(REGISTRY)
    monkeypatch.setattr(transformers, "__version__", version)
    monkeypatch.setattr(megatron.bridge, "models", sys.modules[REGISTRY])
    monkeypatch.delitem(sys.modules, REGISTRY)
    if drop_ergo:
        _drop_ergo_modules(monkeypatch)
    return importlib.import_module(REGISTRY)


@pytest.mark.parametrize("version", ["5.24.1", "5.25.0.dev0"])
def test_ergo_is_not_imported_below_the_transformers_gate(bridge_runtime, monkeypatch, version):
    registry = _import_registry(monkeypatch, version, drop_ergo=True)
    assert not hasattr(registry, "ErgoBridge")
    assert ERGO_PACKAGE not in sys.modules, f"Transformers {version} imported {ERGO_PACKAGE}"


@pytest.mark.parametrize("version", ["5.25.0", "5.25.1", "5.26.0.dev0"])
def test_ergo_is_registered_from_the_transformers_gate(bridge_runtime, monkeypatch, version):
    pytest.importorskip("transformers", minversion=et.TRANSFORMERS_MIN_VERSION)
    from megatron.bridge.models.ergo.ergo_bridge import ErgoBridge

    registry = _import_registry(monkeypatch, version, drop_ergo=False)
    assert registry.ErgoBridge is ErgoBridge
    assert ERGO_ARCHITECTURE in bridge_runtime.list_supported_models()


def _import_ergo_package(monkeypatch, version: str):
    """Import a fresh Ergo package while transformers' installed version reads ``version``."""
    registry = importlib.import_module(REGISTRY)
    real_version = importlib.metadata.version
    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda package: version if package == "transformers" else real_version(package),
    )
    _drop_ergo_modules(monkeypatch)
    monkeypatch.setattr(registry, "ergo", None, raising=False)
    return importlib.import_module(ERGO_PACKAGE)


def test_ergo_modules_import_below_the_gate_and_the_bridge_refuses(monkeypatch):
    package = _import_ergo_package(monkeypatch, "5.24.1")
    for module in ("ergo_config", "ergo_builder", "modeling.blocks", "modeling.rope"):
        importlib.import_module(f"{ERGO_PACKAGE}.{module}")
    assert package.ErgoModelBuilder is sys.modules[f"{ERGO_PACKAGE}.ergo_builder"].ErgoModelBuilder
    star: dict = {}
    exec(f"from {ERGO_PACKAGE} import *", star)  # pylint: disable=exec-used
    assert "ErgoModelConfig" in star and "ErgoBridge" not in star
    with pytest.raises(ImportError, match=r"transformers>=5\.25"):
        from megatron.bridge.models.ergo import ErgoBridge  # noqa: F401
    with pytest.raises(ImportError, match=r"transformers>=5\.25"):
        importlib.import_module(f"{ERGO_PACKAGE}.ergo_bridge")


def test_ergo_bridge_imports_from_the_gate():
    pytest.importorskip("transformers", minversion=et.TRANSFORMERS_MIN_VERSION)
    from megatron.bridge.models.ergo import ErgoBridge
    from megatron.bridge.models.ergo.ergo_bridge import ErgoBridge as bridge_class

    assert ErgoBridge is bridge_class
