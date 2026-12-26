# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Import-time Transformer Engine DType compatibility of the MFSDP v2 MXFP8 buffer module."""

import importlib
import pathlib
import sys
import types
from collections.abc import Iterator

import pytest

_MODULE = "megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.quantized_dbuffer"
_PARENT = _MODULE.rpartition(".")[0]


class _PublicDType:
    kFloat8E4M3 = object()


class _ExtensionDType:
    kFloat8E4M3 = object()


class _StubTE:
    """Installs stub Transformer Engine modules and imports the buffer module fresh."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch):
        self._monkeypatch = monkeypatch

    def import_buffer_module(self, *, export_public_dtype: bool) -> types.ModuleType:
        te = types.ModuleType("transformer_engine.pytorch")
        if export_public_dtype:
            setattr(te, "DType", _PublicDType)
        mxfp8_tensor = types.ModuleType("transformer_engine.pytorch.tensor.mxfp8_tensor")
        setattr(mxfp8_tensor, "MXFP8Quantizer", type("MXFP8Quantizer", (), {}))
        setattr(mxfp8_tensor, "MXFP8Tensor", type("MXFP8Tensor", (), {}))
        tex = types.ModuleType("transformer_engine_torch")
        setattr(tex, "DType", _ExtensionDType)
        stubs = {
            "transformer_engine": types.ModuleType("transformer_engine"),
            "transformer_engine.pytorch": te,
            "transformer_engine.pytorch.tensor": types.ModuleType(
                "transformer_engine.pytorch.tensor"
            ),
            "transformer_engine.pytorch.tensor.mxfp8_tensor": mxfp8_tensor,
            "transformer_engine_torch": tex,
        }
        for name, module in stubs.items():
            self._monkeypatch.setitem(sys.modules, name, module)

        # Register missing parent packages without executing their __init__ modules,
        # which pull in the full Megatron Core dependency set.
        repo_root = pathlib.Path(__file__).resolve().parents[4]
        parts = _PARENT.split(".")
        for depth in range(1, len(parts) + 1):
            name = ".".join(parts[:depth])
            if name not in sys.modules:
                package = types.ModuleType(name)
                package.__path__ = [str(repo_root.joinpath(*parts[:depth]))]
                self._monkeypatch.setitem(sys.modules, name, package)

        self._monkeypatch.delitem(sys.modules, _MODULE, raising=False)
        parent = sys.modules.get(_PARENT)
        if parent is not None and hasattr(parent, "quantized_dbuffer"):
            self._monkeypatch.delattr(parent, "quantized_dbuffer")
        return importlib.import_module(_MODULE)


@pytest.fixture
def stub_te(monkeypatch: pytest.MonkeyPatch) -> Iterator[_StubTE]:
    """Yield the stub helper and restore every module imported during the test."""
    saved_modules = dict(sys.modules)
    parent = saved_modules.get(_PARENT)
    parent_had_attr = parent is not None and hasattr(parent, "quantized_dbuffer")
    parent_attr = getattr(parent, "quantized_dbuffer", None)
    try:
        yield _StubTE(monkeypatch)
    finally:
        for name in set(sys.modules) - set(saved_modules):
            del sys.modules[name]
        sys.modules.update(saved_modules)
        if parent_had_attr:
            setattr(parent, "quantized_dbuffer", parent_attr)


def test_mxfp8_dtype_uses_public_te_dtype_when_exported(stub_te: _StubTE):
    module = stub_te.import_buffer_module(export_public_dtype=True)

    assert module._MXFP8_DTYPE is _PublicDType.kFloat8E4M3


def test_mxfp8_dtype_falls_back_to_extension_dtype_when_te_dtype_missing(stub_te: _StubTE):
    module = stub_te.import_buffer_module(export_public_dtype=False)

    assert module._MXFP8_DTYPE is _ExtensionDType.kFloat8E4M3
