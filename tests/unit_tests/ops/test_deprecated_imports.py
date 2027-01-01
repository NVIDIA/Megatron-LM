# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Regression coverage for moved modules and their deprecated import paths."""

import ast
import importlib
import importlib.util
import pickle
import re
import sys
import warnings
from pathlib import Path
from types import ModuleType
from unittest import mock

import pytest

from megatron.core.ops import _compat
from tests.unit_tests.ops.deprecated_paths import EXPORTS, FORWARDED

REPO_ROOT = Path(__file__).resolve().parents[3]


def _module_file(name):
    path = REPO_ROOT.joinpath(*name.split('.'))
    return path.with_suffix('.py') if path.with_suffix('.py').is_file() else path / '__init__.py'


@pytest.fixture(params=[('first',), ('first', 'second')], ids=['one-target', 'two-targets'])
def synthetic_forwarder(request, tmp_path, monkeypatch):
    """Create importable forwarders without depending on any migrated operation family."""
    package = '_ops_compat_fixture'
    root = tmp_path / package
    root.mkdir()
    targets = tuple(f'{package}.{name}' for name in request.param)
    forwarder = (
        'from megatron.core.ops._compat import deprecated_module\n'
        f'__getattr__, __dir__ = deprecated_module(__name__, *{targets!r}, '
        'removal_version="99.0")\n'
    )
    exporting = (
        'from megatron.core.ops._compat import deprecated_module\n'
        f'__getattr__, __dir__ = deprecated_module(__name__, {targets[0]!r}, '
        f'exports={{"other": "{package}.second"}}, removal_version="99.0")\n'
    )
    sources = {
        '__init__.py': '',
        'first.py': '__all__ = ["public"]\npublic = object()\n_private = object()\nshared = object()\n',
        'second.py': 'other = object()\n_other_private = object()\nshared = object()\n',
        'legacy.py': forwarder,
        'exporting.py': exporting,
        'legacy_package/__init__.py': forwarder,
        'legacy_package/child.py': 'value = object()\n',
    }
    for filename, source in sources.items():
        path = root / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        yield package, targets
    finally:
        for name in list(sys.modules):
            if name == package or name.startswith(package + '.'):
                del sys.modules[name]


def test_synthetic_forwarder_import_is_lazy(synthetic_forwarder):
    """Import and dunder probes warn once without loading optional implementations."""
    package, targets = synthetic_forwarder
    old = f'{package}.legacy'
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', DeprecationWarning)
        module = importlib.import_module(old)
        assert importlib.import_module(old) is module
        assert not hasattr(module, '__wrapped__')
        assert not hasattr(module, '__path__')
    assert len(caught) == 1
    assert caught[0].category is DeprecationWarning
    message = str(caught[0].message)
    assert old in message and targets[0] in message and '99.0' in message
    assert all(target not in sys.modules for target in targets)


def test_synthetic_forwarder_attribute_resolution(synthetic_forwarder):
    """Attributes retain canonical identity, including private names and target precedence."""
    package, targets = synthetic_forwarder
    with pytest.warns(DeprecationWarning):
        module = importlib.import_module(f'{package}.legacy')
    public = module.public
    first = sys.modules[targets[0]]
    assert public is first.public
    assert module._private is first._private
    assert module.shared is first.shared
    if len(targets) == 2:
        assert targets[1] not in sys.modules
        other = module.other
        second = sys.modules[targets[1]]
        assert other is second.other
        assert module._other_private is second._other_private
    with pytest.raises(AttributeError, match='missing_export'):
        getattr(module, 'missing_export')


def test_synthetic_forwarder_wildcard_exports(synthetic_forwarder):
    """Wildcard imports honor explicit exports and discover public names on other targets."""
    package, targets = synthetic_forwarder
    old = f'{package}.legacy'
    with pytest.warns(DeprecationWarning):
        module = importlib.import_module(old)
    expected = {'public'}
    if len(targets) == 2:
        expected.update(('other', 'shared'))
    assert set(module.__all__) == expected
    namespace = {}
    exec(f'from {old} import *', namespace)
    assert set(namespace) - {'__builtins__'} == expected
    for name in expected:
        assert namespace[name] is getattr(module, name)
    expected_dir = {name for target in targets for name in dir(sys.modules[target])}
    assert dir(module) == sorted(expected_dir)


def test_synthetic_forwarder_package_child_is_lazy(synthetic_forwarder):
    """A real child import must not load the parent package's implementation targets."""
    package, targets = synthetic_forwarder
    old = f'{package}.legacy_package'
    with pytest.warns(DeprecationWarning):
        parent = importlib.import_module(old)
    namespace = {}
    exec(f'from {old} import child', namespace)
    assert namespace['child'] is importlib.import_module(f'{old}.child')
    assert parent.child is namespace['child']
    assert all(target not in sys.modules for target in targets)
    # The import system binds the child on the forwarder itself, not on its targets.
    assert vars(parent)['child'] is namespace['child']
    assert not hasattr(importlib.import_module(targets[0]), 'child')


def test_synthetic_forwarder_writes_reach_the_implementation(synthetic_forwarder, monkeypatch):
    """Patching through the old path changes the module the name is read from."""
    package, targets = synthetic_forwarder
    old = f'{package}.legacy'
    with pytest.warns(DeprecationWarning):
        module = importlib.import_module(old)
    first = importlib.import_module(targets[0])
    original, replacement = first.public, object()
    if len(targets) == 2:
        # With several homes there is no single module to write to, so the write fails loudly.
        with pytest.raises(AttributeError, match='several modules'):
            module.public = replacement
        assert first.public is original and 'public' not in vars(module)
        return
    with mock.patch(f'{old}.public', replacement):
        assert first.public is replacement and module.public is replacement
    assert first.public is original and 'public' not in vars(module)
    inner = object()
    monkeypatch.setattr(module, 'public', replacement)
    monkeypatch.setattr(module, 'public', inner)
    assert first.public is inner
    monkeypatch.undo()
    assert first.public is original and module.public is original and 'public' not in vars(module)
    # Nested patches unwind in order, including an inner patch that restores the original for a
    # while: the outer patch keeps the name on the forwarder, so the inner one undoes by assignment.
    for value in (inner, original):
        with mock.patch(f'{old}.public', replacement):
            with mock.patch.object(module, 'public', value, create=True):
                assert first.public is value and module.public is value
            assert first.public is replacement
        assert first.public is original and 'public' not in vars(module)
    # Patching a name the implementation lacks adds it there, and the undo removes it again.
    with mock.patch(f'{old}.added', replacement, create=True):
        assert first.added is replacement
    assert not hasattr(first, 'added') and 'added' not in vars(module)
    # Reads of a patched name come from the implementation, even while it is patched there too.
    with mock.patch(f'{old}.public', replacement):
        with mock.patch.object(first, 'public', inner):
            assert module.public is inner
        assert module.public is replacement
    assert module.public is original
    module.public = replacement
    del module.public
    assert first.public is original and 'public' not in vars(module)
    # Assigning the original back also ends the write.
    module.public = replacement
    module.public = original
    assert first.public is original and 'public' not in vars(module)


@pytest.mark.parametrize('create', [False, True], ids=['existing', 'create'])
def test_synthetic_forwarder_same_value_writes(synthetic_forwarder, monkeypatch, create):
    """Writing the value a name already holds through the old path starts a write like any other."""
    package, targets = synthetic_forwarder
    if len(targets) == 2:
        pytest.skip('a forwarder with several targets refuses writes')
    with pytest.warns(DeprecationWarning):
        module = importlib.import_module(f'{package}.legacy')
    first = importlib.import_module(targets[0])
    original = first.public
    with mock.patch.object(module, 'public', module.public, create=create):
        assert first.public is original and module.public is original
    assert first.public is original and 'public' not in vars(module)
    with mock.patch(f'{package}.legacy.public', original, create=create):
        assert first.public is original
    assert first.public is original and 'public' not in vars(module)
    monkeypatch.setattr(module, 'public', original)
    assert first.public is original
    monkeypatch.undo()
    assert first.public is original and 'public' not in vars(module)
    module.public = module.public
    assert first.public is original
    del module.public
    assert first.public is original and 'public' not in vars(module)


def test_specs_load_through_forwarders(tmp_path, monkeypatch):
    """``--spec`` and ``(module, name)`` specs resolve names a forwarder serves lazily.

    Checkpoints record their ``--spec``, so an old path must keep loading the training spec and
    finding its inference counterpart after the spec module moves.
    """
    from megatron.core.transformer.spec_utils import import_module as import_spec
    from megatron.training.argument_utils import _hybrid_inference_stack_spec

    package = '_ops_spec_fixture'
    root = tmp_path / package
    root.mkdir()
    (root / '__init__.py').write_text('')
    (root / 'specs.py').write_text(
        'from megatron.core.transformer.spec_utils import ModuleSpec\n'
        'foo_stack_spec = ModuleSpec(module=object)\n'
        'foo_inference_stack_spec = ModuleSpec(module=object)\n'
        'wide_residual_foo_inference_stack_spec = ModuleSpec(module=object)\n'
        'alias_stack_spec = foo_stack_spec\n'
        '_private_stack_spec = ModuleSpec(module=object)\n'
        '_private_inference_stack_spec = ModuleSpec(module=object)\n'
        'bar_stack_spec = ModuleSpec(module=object)\n'
    )
    (root / 'old_specs.py').write_text(
        'from megatron.core.ops._compat import deprecated_module\n'
        f'__getattr__, __dir__ = deprecated_module(__name__, "{package}.specs")\n'
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            specs = importlib.import_module(f'{package}.specs')
            counterparts = (
                ('foo_stack_spec', False, specs.foo_inference_stack_spec),
                ('alias_stack_spec', False, specs.foo_inference_stack_spec),
                ('foo_stack_spec', True, specs.wide_residual_foo_inference_stack_spec),
                ('_private_stack_spec', False, specs._private_inference_stack_spec),
                ('bar_stack_spec', False, None),
            )
            for path in (specs.__name__, f'{package}.old_specs'):
                assert import_spec((path, 'foo_stack_spec')) is specs.foo_stack_spec
                with pytest.raises(ImportError, match='missing_stack_spec'):
                    import_spec((path, 'missing_stack_spec'))
                for name, wide_residual, counterpart in counterparts:
                    found = _hybrid_inference_stack_spec([path, name], wide_residual=wide_residual)
                    assert found is counterpart, (path, name, wide_residual)
    finally:
        for name in list(sys.modules):
            if name == package or name.startswith(package + '.'):
                del sys.modules[name]


def test_synthetic_forwarder_exports(synthetic_forwarder):
    """Re-exported names resolve from their defining module and form the forwarder's __all__."""
    package, targets = synthetic_forwarder
    old = f'{package}.exporting'
    with pytest.warns(DeprecationWarning):
        module = importlib.import_module(old)
    assert module.__all__ == ['other']
    assert f'{package}.second' not in sys.modules
    second = importlib.import_module(f'{package}.second')
    assert module.other is second.other
    assert module.public is importlib.import_module(targets[0]).public
    assert 'other' in dir(module)
    namespace = {}
    exec(f'from {old} import *', namespace)
    assert set(namespace) - {'__builtins__'} == {'other'}
    original, replacement = second.other, object()
    with mock.patch(f'{old}.other', replacement):
        assert second.other is replacement
    assert second.other is original


@pytest.mark.parametrize('old,targets', FORWARDED.items())
def test_forwarder_targets_exist(old, targets):
    """Every compatibility path must resolve to an implementation in this PR."""
    assert _module_file(old).is_file()
    for target in targets:
        assert _module_file(target).is_file(), target


@pytest.mark.parametrize('old,targets', FORWARDED.items())
def test_forwarder_import_is_lazy(old, targets, monkeypatch):
    """Importing a deprecated path or probing dunders must not load its targets."""

    def unexpected_import(name):
        pytest.fail(f'{old} eagerly imported {name}')

    monkeypatch.setattr(_compat, 'import_module', unexpected_import)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', DeprecationWarning)
        module = importlib.import_module(old)
        # Other tests may have already imported this path. Reload exercises its body again.
        if not any(old in str(item.message) for item in caught):
            module = importlib.reload(module)
    assert any(old in str(item.message) and targets[0] in str(item.message) for item in caught)
    if old.startswith(
        ('megatron.core.ssm.', 'megatron.core.transformer.experimental_attention_variant.')
    ):
        # These moves land in 0.22; their forwarders go two minor releases later.
        assert any('Megatron Core 0.24' in str(item.message) for item in caught)
    assert not hasattr(module, '__wrapped__')


@pytest.mark.parametrize('old,targets', FORWARDED.items())
def test_forwarder_preserves_exports(old, targets, monkeypatch):
    """Wildcard imports and private names resolve to the canonical objects."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        module = importlib.import_module(old)
    implementation = ModuleType(targets[0])
    implementation.public = object()
    implementation._private = object()
    implementation.__all__ = ['public']
    for target in targets:
        monkeypatch.setitem(sys.modules, target, implementation)
    assert module.public is implementation.public
    assert module._private is implementation._private
    assert 'public' in dir(module)
    if old in EXPORTS:
        # A historical package's wildcard surface is its own re-export list.
        assert module.__all__ == list(EXPORTS[old])
    else:
        namespace = {}
        exec(f'from {old} import *', namespace)
        assert namespace['public'] is implementation.public
        assert '_private' not in namespace
    with pytest.raises(AttributeError):
        getattr(module, 'missing_export')


@pytest.mark.parametrize('old,exports', EXPORTS.items())
def test_historical_package_exports_resolve_canonically(old, exports):
    """Each re-exported name is the object defined at its canonical home."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        module = importlib.import_module(old)
    assert module.__all__ == list(exports)
    for name, home in exports.items():
        # A home that is not a module in this tree is a stale entry, not a missing kernel.
        assert _module_file(home).is_file(), f'{old}.{name}: {home} does not exist'
        try:
            canonical = getattr(importlib.import_module(home), name)
        except ImportError as exc:
            if (exc.name or '').startswith('megatron'):
                raise
            continue  # an optional third-party kernel library is absent in this environment
        assert getattr(module, name) is canonical, name


def test_canonical_packages_do_not_reexport():
    """An operation package ``__init__`` is its contract: docstring, typing and protocols only."""
    allowed_imports = ('__future__', 'typing')
    violations = []
    for path in sorted((REPO_ROOT / 'megatron/core/ops').rglob('__init__.py')):
        relative = path.relative_to(REPO_ROOT)
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
                continue
            if isinstance(node, ast.ImportFrom) and node.module in allowed_imports:
                continue
            if isinstance(node, ast.If) and ast.unparse(node.test) == 'TYPE_CHECKING':
                continue
            if isinstance(node, ast.ClassDef):
                continue
            violations.append(f'{relative}:{node.lineno}: {ast.unparse(node).splitlines()[0]}')
    assert not violations, '\n'.join(violations)


def test_package_child_import_stays_lazy(monkeypatch):
    """Importing a deprecated child must not probe optional kernels in its parent."""

    def unexpected_import(name):
        assert not name.startswith('megatron.core.ops.ssm.mamba2'), name
        return importlib.import_module(name)

    monkeypatch.setattr(_compat, 'import_module', unexpected_import)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        package = importlib.import_module('megatron.core.ssm.ops.mamba2')
        monkeypatch.delattr(package, 'ssd_combined', raising=False)
        child = package.ssd_combined
    assert child.__name__ == 'megatron.core.ssm.ops.mamba2.ssd_combined'


def test_old_ssm_entry_points_preserve_missing_dependency_behavior(monkeypatch):
    """The historical optional entry points are None without kernels and can still be patched."""
    names = ['mamba_chunk_scan_combined_varlen', 'causal_conv1d_varlen_fn']
    kernels = set(EXPORTS['megatron.core.ssm.ops'].values())
    real_import = _compat.import_module

    def unavailable(name):
        if name in kernels:
            raise ImportError('optional kernel unavailable')
        return real_import(name)

    monkeypatch.setattr(_compat, 'import_module', unavailable)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        old = importlib.import_module('megatron.core.ssm.ops')
    try:
        assert old.__all__ == names
        assert old.mamba_chunk_scan_combined_varlen is None
        assert old.causal_conv1d_varlen_fn is None
        # The forwarder now holds each fallback, so writes stay on it and every undo restores
        # None. A write that reached for the kernels would raise ImportError here.
        replacement = object()
        for name in names:
            with mock.patch.object(old, name, replacement):
                assert getattr(old, name) is replacement
            assert getattr(old, name) is None
            with mock.patch(f'megatron.core.ssm.ops.{name}', replacement):
                assert getattr(old, name) is replacement
            assert getattr(old, name) is None
            with pytest.MonkeyPatch.context() as patcher:
                patcher.setattr(old, name, replacement)
                assert getattr(old, name) is replacement
            assert getattr(old, name) is None
            setattr(old, name, replacement)
            assert getattr(old, name) is replacement
            delattr(old, name)
            assert getattr(old, name) is None
    finally:
        # Later tests read the real kernels; drop the fallbacks this test made the forwarder hold.
        for name in names:
            vars(old).pop(name, None)
    # The fallback belongs to the deprecated path only; the canonical package exports nothing.
    assert not hasattr(importlib.import_module('megatron.core.ops.ssm'), '__all__')


def test_old_ssm_entry_points_write_through_to_importable_kernels(monkeypatch):
    """With importable kernels, writes to the optional entry points reach the kernel modules."""
    exports = EXPORTS['megatron.core.ssm.ops']
    kernels = {home: ModuleType(home) for home in exports.values()}
    for name, home in exports.items():
        setattr(kernels[home], name, object())
    real_import = _compat.import_module

    def importable(name):
        return kernels.get(name) or real_import(name)

    monkeypatch.setattr(_compat, 'import_module', importable)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        old = importlib.import_module('megatron.core.ssm.ops')
    replacement = object()
    for name, home in exports.items():
        original = getattr(kernels[home], name)
        assert getattr(old, name) is original and name not in vars(old)
        with mock.patch.object(old, name, replacement):
            assert getattr(kernels[home], name) is replacement
        assert getattr(kernels[home], name) is original and name not in vars(old)


def test_gdn_package_exports_canonical_classes():
    """The historical package exposes the GDN and KDA classes used in hybrid specs."""
    from megatron.core.ops.ssm.gated_delta.common import GatedDeltaNetSubmodules
    from megatron.core.ops.ssm.gated_delta.gdn import GatedDeltaNet
    from megatron.core.ops.ssm.gated_delta.gdn2 import GatedDeltaNet2
    from megatron.core.ops.ssm.gated_delta.kda import (
        HAVE_FLA_KDA,
        KimiDeltaAttention,
        KimiDeltaAttentionSubmodules,
    )

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        old = importlib.import_module('megatron.core.ssm.gated_delta_net')
    from megatron.core.extensions.transformer_engine import HAVE_TE_GDN

    assert old.GatedDeltaNet is GatedDeltaNet
    assert old.GatedDeltaNet2 is GatedDeltaNet2
    assert old.GatedDeltaNetSubmodules is GatedDeltaNetSubmodules
    assert old.KimiDeltaAttention is KimiDeltaAttention
    assert old.KimiDeltaAttentionSubmodules is KimiDeltaAttentionSubmodules
    assert old.HAVE_FLA_KDA is HAVE_FLA_KDA
    assert old.HAVE_TE_GDN is HAVE_TE_GDN
    namespace = {}
    exec('from megatron.core.ssm.gated_delta_net import *', namespace)
    assert namespace['GatedDeltaNet'] is GatedDeltaNet
    assert set(namespace) - {'__builtins__'} == set(EXPORTS['megatron.core.ssm.gated_delta_net'])


@pytest.mark.skipif(
    "megatron.core.tensor_parallel.cross_entropy" not in FORWARDED,
    reason="moved in another PR of this stack",
)
def test_cross_entropy_keeps_its_package_export_and_selector_path():
    """The names callers reached through a package or module that stays keep resolving."""
    from megatron.core import tensor_parallel
    from megatron.core.models import backends as model_backends
    from megatron.core.ops.loss import backends, cross_entropy

    assert (
        tensor_parallel.vocab_parallel_cross_entropy is cross_entropy.vocab_parallel_cross_entropy
    )
    assert model_backends.select_cross_entropy is backends.select_cross_entropy
    assert model_backends.CrossEntropyTarget is backends.CrossEntropyTarget


@pytest.mark.parametrize(
    'old,symbol',
    [
        pair
        for pair in [
            ('megatron.core.ssm.ssm_inference', 'SSMChunking'),
            ('megatron.core.ssm.mamba_mixer', 'MambaMixer'),
            ('megatron.core.ssm.gated_delta_product', 'GatedDeltaProductMixer'),
            ('megatron.core.transformer.experimental_attention_variant.dsa', 'DSAttention'),
            ('megatron.core.tensor_parallel.cross_entropy', 'VocabParallelCrossEntropy'),
            ('megatron.core.fusions.fused_layer_norm', 'FusedLayerNorm'),
            ('megatron.core.transformer.torch_norm', 'WrappedTorchNorm'),
            ('megatron.core.transformer.torch_norm', 'L2Norm'),
        ]
        if pair[0] in FORWARDED  # each family's move adds its entry
    ],
)
def test_canonical_identity_and_legacy_pickle(old, symbol):
    """Old pickle GLOBAL records and (module, name) specs load the class at its canonical path."""
    from megatron.core.transformer.spec_utils import import_module as import_spec

    canonical = importlib.import_module(EXPORTS.get(old, {}).get(symbol, FORWARDED[old][0]))
    expected = getattr(canonical, symbol)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        alias = importlib.import_module(old)
        assert getattr(alias, symbol) is expected
        restored = pickle.loads(f'c{old}\n{symbol}\n.'.encode())
        assert import_spec((old, symbol)) is expected
    assert restored is expected
    assert expected.__module__ == canonical.__name__
    assert pickle.loads(pickle.dumps(expected)) is expected


def test_internal_imports_resolve_after_move():
    """Catch stale relative imports, including the Mamba context-parallel regression."""
    sources = set((REPO_ROOT / 'megatron/core/ops').rglob('*.py'))
    sources.update(_module_file(target) for targets in FORWARDED.values() for target in targets)
    missing = []
    for path in sorted(sources):
        package = '.'.join(path.relative_to(REPO_ROOT).parent.parts)
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.ImportFrom):
                continue
            module = '.' * node.level + (node.module or '')
            module = importlib.util.resolve_name(module, package) if node.level else module
            if module.startswith('megatron.') and not _module_file(module).is_file():
                missing.append(f'{path.relative_to(REPO_ROOT)}:{node.lineno}: {module}')
    assert not missing, '\n'.join(missing)


def test_in_tree_code_uses_canonical_imports():
    """Production code and tests must exercise implementations instead of the aliases.

    String constants count too: a ``mock.patch`` target or a module name passed to a helper
    that still spells an old path would patch or inspect the forwarder, not the implementation.
    """
    # The stack moves one family at a time; unmoved modules retain their original paths.
    obsolete = tuple(name + '.' for name in FORWARDED)
    old_names = sorted(FORWARDED, key=len, reverse=True)
    stale_text = re.compile(
        '|'.join(
            [rf'(?<![\w.]){re.escape(name)}(?!\w)' for name in old_names]
            + [rf'(?<![\w/]){re.escape(name.replace(".", "/"))}(?:\.py|/)' for name in old_names]
        )
    )
    # Tuning reads persisted module scopes and table keys recorded before the SSM move.
    legacy_tuning_strings = {
        ('megatron/core/tuning/selection.py', 'megatron.core.ssm.ops.'),
        (
            'tests/unit_tests/tuning/test_autotune_policy.py',
            'megatron.core.ssm.ops.mamba2.ssd_bmm._fake_kernel',
        ),
    }
    violations = []
    for folder in ('megatron', 'tests', 'examples', 'tools'):
        for path in (REPO_ROOT / folder).rglob('*.py'):
            relative = path.relative_to(REPO_ROOT)
            if relative.parts[:3] == ('tests', 'unit_tests', 'ops'):
                continue
            package = '.'.join(relative.parent.parts)
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    if (
                        old_names
                        and stale_text.search(node.value)
                        and (relative.as_posix(), node.value) not in legacy_tuning_strings
                    ):
                        violations.append(f'{relative}:{node.lineno}')
                    continue
                names = []
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    module = '.' * node.level + (node.module or '')
                    if node.level:
                        module = importlib.util.resolve_name(module, package)
                    names = [module] + [f'{module}.{a.name}' for a in node.names]
                if any(name in FORWARDED or name.startswith(obsolete) for name in names):
                    violations.append(f'{relative}:{node.lineno}')
    assert not violations, '\n'.join(violations)


@pytest.mark.parametrize(
    'source,moved,rejected',
    [
        ('from megatron.core.ssm.mamba_layer import MambaLayer', True, False),
        ('from .mlp_layer import MLPLayer', True, False),
        (
            'from megatron.core.transformer.experimental_attention_variant.dsa import DSAttention',
            True,
            False,
        ),
        ('from megatron.core.ops.ssm.mamba2.mixer import MambaMixer', True, False),
        ('import megatron.core.ssm.mamba_mixer', False, False),
        ('import megatron.core.ssm.mamba_mixer', True, True),
        ('from megatron.core.ssm import mamba_mixer', True, True),
        ('from .mamba_mixer import MambaMixer', True, True),
        ('from . import mamba_mixer', True, True),
        ('from megatron.core.ssm.ops.mamba2 import ssd_combined', True, True),
        ('target = "megatron.core.ssm.mamba_layer.MambaLayer"', True, False),
        ('target = "megatron.core.ssm.mamba_mixer.MambaMixer"', False, False),
        ('target = "megatron.core.ssm.mamba_mixer.MambaMixer"', True, True),
        ('target = "megatron.core.ssm.mamba_mixer_extra"', True, False),
        ('target = "megatron/core/ssm/mamba_mixer.py"', True, True),
        ('target = "megatron/core/ssm/ops/"', True, True),
    ],
)
def test_canonical_import_check_tracks_partial_moves(
    source, moved, rejected, tmp_path, monkeypatch
):
    """Allow later slices while detecting stale imports inside an unmoved SSM module."""
    path = tmp_path / 'megatron/core/ssm/mamba_layer.py'
    path.parent.mkdir(parents=True)
    path.write_text(source + '\n')
    forwarded = {
        'megatron.core.ssm.mamba_mixer': ('megatron.core.ops.ssm.mamba2.mixer',),
        'megatron.core.ssm.ops': ('megatron.core.ops.ssm',),
    }
    monkeypatch.setattr(sys.modules[__name__], 'REPO_ROOT', tmp_path)
    monkeypatch.setattr(sys.modules[__name__], 'FORWARDED', forwarded if moved else {})
    if rejected:
        with pytest.raises(AssertionError, match='megatron/core/ssm/mamba_layer.py:1'):
            test_in_tree_code_uses_canonical_imports()
    else:
        test_in_tree_code_uses_canonical_imports()
