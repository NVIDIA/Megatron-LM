# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Unit tests for the activation-strategy runtime on a small owner module."""

import copy
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from megatron.core.activation_policy import (
    CheckpointStrategy,
    CheckpointWithoutOutputStrategy,
    Event,
    Strategy,
    has_strategy,
    installed_strategies,
)
from megatron.core.activation_policy import runtime as runtime_module
from megatron.core.tensor_parallel.random import (
    CheckpointWithoutOutput,
    CheckpointWithoutOutputManager,
    initialize_rng_tracker,
)
from megatron.core.transformer.module import MegatronModule


class _Owner(MegatronModule):
    """norm -> linear branch -> residual add, the shape of a transformer sub-block."""

    def __init__(self, hidden=16):
        super().__init__(_Config())
        self.pg_collection = SimpleNamespace(tp=None)
        self.norm = nn.LayerNorm(hidden)
        self.linear = nn.Linear(hidden, hidden)

    def _bda(self, branch_out, residual):
        return branch_out + residual

    def forward(self, x):
        normed = self.norm(x)
        branch = self.linear(normed)
        return self._bda(branch, x)


def _run(owner, x):
    x = x.detach().clone().requires_grad_(True)
    out = owner(x)
    out.sum().backward()
    grads = {n: p.grad.detach().clone() for n, p in owner.named_parameters()}
    return out.detach(), x.grad.detach(), grads


@pytest.fixture
def rng_tracker():
    # The checkpoint primitives save and restore the CUDA RNG tracker's states.
    initialize_rng_tracker(force_reset=True)


def _install(owner, *strategies):
    for strategy in strategies:
        owner.register_activation_strategy(strategy)


def _recompute_norm(owner):
    return CheckpointWithoutOutputStrategy(region=owner.norm, release_event=owner._bda)


class TestInstall:
    def test_without_strategies_nothing_is_hooked(self):
        owner = _Owner()
        x = torch.randn(2, 16)
        torch.testing.assert_close(owner(x), owner.linear(owner.norm(x)) + x)
        assert installed_strategies(owner) == {}
        assert "_bda" not in owner.__dict__ and "_call_impl" not in owner.norm.__dict__

    def test_method_checkpoint_can_be_inspected_and_removed(self):
        owner = _Owner()
        original = owner._bda
        handle = owner.register_activation_strategy(CheckpointStrategy(original))
        assert has_strategy(owner, original, CheckpointStrategy)
        assert has_strategy(owner, owner._bda, CheckpointStrategy)
        owner.remove_activation_strategy(handle)
        assert not has_strategy(owner, original, CheckpointStrategy)
        assert owner._bda == original

    def test_install_selects_a_callable_without_replacing_module_dispatch(self):
        owner = _Owner()
        norm, linear = owner.norm, owner.linear
        keys = tuple(owner.state_dict())
        handle = owner.register_activation_strategy(_recompute_norm(owner))
        assert dict(owner.named_children())["norm"] is norm
        assert tuple(owner.state_dict()) == keys
        assert isinstance(owner.norm, nn.LayerNorm)
        assert "_call_impl" not in vars(owner.norm) and "forward" not in vars(owner.norm)
        assert owner.linear is linear
        owner.remove_activation_strategy(handle)
        assert owner.norm is norm
        assert installed_strategies(owner) == {}

    def test_points_given_by_name_are_rejected(self):
        owner = _Owner()
        with pytest.raises(TypeError, match="child module or a method"):
            _install(owner, CheckpointStrategy("_bda"))

    def test_deepcopy_remaps_owner_and_standalone_child(self):
        owners = []

        class RecordOwner(Strategy):
            def get_forward_func(self, owner, forward):
                return partial(self.record, owner, forward)

            def record(self, owner, forward, *args, **kwargs):
                owners.append(owner)
                return forward(*args, **kwargs)

        owner = _Owner()
        _install(owner, RecordOwner(owner.norm))
        clone = copy.deepcopy(owner)
        standalone = copy.deepcopy(owner.norm)
        x = torch.randn(2, 16)
        forward_func = clone.norm
        assert owners == []
        torch.testing.assert_close(forward_func(x), standalone(x))
        assert owners == [clone]
        replacement = _Owner()
        replacement.norm = standalone
        _install(replacement, RecordOwner(standalone))
        replacement.norm(x)
        assert owners == [clone, replacement]

    def test_install_and_uninstall_preserve_custom_dispatch(self):
        owner = _Owner()
        patched = owner.norm._call_impl
        owner.norm._call_impl = patched
        handle = owner.register_activation_strategy(_recompute_norm(owner))
        assert owner.norm.__dict__["_call_impl"] is patched
        owner.remove_activation_strategy(handle)
        assert owner.norm.__dict__["_call_impl"] is patched

    def test_conflicting_strategies_raise(self):
        owner = _Owner()
        with pytest.raises(ValueError):
            _install(owner, _recompute_norm(owner), CheckpointStrategy(owner.norm))

    def test_removing_a_strategy_preserves_other_regions(self):
        owner = _Owner()
        original_norm, original_linear = owner.norm, owner.linear
        norm = owner.register_activation_strategy(_recompute_norm(owner))
        owner.register_activation_strategy(CheckpointStrategy(owner.linear))
        owner.remove_activation_strategy(norm)
        assert "_bda" not in vars(owner)
        assert owner.norm is original_norm
        assert owner.linear is not original_linear
        assert list(installed_strategies(owner)) == [owner.linear]


@pytest.mark.usefixtures("rng_tracker")
class TestPolicies:
    def _reference(self, x):
        torch.manual_seed(0)
        owner = _Owner().cuda()
        return owner, _run(owner, x)

    @pytest.mark.parametrize("discard_output", [False, True])
    def test_module_hooks_match_on_forward_and_replay(self, discard_output):
        owner = _Owner().cuda()
        owner.linear.register_forward_pre_hook(lambda module, args: (2 * args[0],))
        owner.linear.register_forward_hook(lambda module, args, out: 3 * out)
        x = torch.randn(4, 16, device="cuda")
        expected, dx, grads = _run(owner, x)
        owner.zero_grad()
        strategy = (
            CheckpointWithoutOutputStrategy(owner.linear, release_event=owner._bda)
            if discard_output
            else CheckpointStrategy(owner.linear)
        )
        _install(owner, strategy)
        actual, actual_dx, actual_grads = _run(owner, x)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual_dx, dx)
        for name, grad in grads.items():
            torch.testing.assert_close(actual_grads[name], grad)

    def test_recompute_releases_output_and_matches(self):
        x = torch.randn(8, 4, 16, device="cuda")
        owner, (ref_out, ref_dx, ref_grads) = self._reference(x)

        _install(owner, _recompute_norm(owner))
        for p in owner.parameters():
            p.grad = None

        seen = {}
        original = owner.norm.forward

        def spy(*args, **kwargs):
            out = original(*args, **kwargs)
            seen.setdefault("out", out)
            return out

        owner.norm.forward = spy
        xi = x.detach().clone().requires_grad_(True)
        out = owner(xi)
        # The norm output was released when the branch output reached the residual add.
        assert seen["out"].untyped_storage().size() == 0
        out.sum().backward()

        assert torch.equal(out.detach(), ref_out)
        assert torch.equal(xi.grad, ref_dx)
        for name, grad in ref_grads.items():
            assert torch.equal(dict(owner.named_parameters())[name].grad, grad), name

    def test_only_amended_branch_exit_releases_the_output(self):
        owner = _Owner().cuda()
        policy = _recompute_norm(owner)
        _install(owner, policy)
        policy.release_on_exit(owner.linear)
        x = torch.randn(4, 16, device="cuda", requires_grad=True)
        normed = owner.norm(x)
        owner._bda(x, x)
        assert normed.untyped_storage().nbytes() > 0
        branch = owner.linear(normed)
        assert normed.untyped_storage().nbytes() == 0
        branch.sum().backward()
        assert normed.untyped_storage().nbytes() > 0

    def test_fine_grained_expert_slot_releases_norm_after_compute(self):
        from megatron.core.models.gpt.fine_grained_callables import (
            build_transformer_layer_callables,
        )
        from megatron.core.transformer.moe.moe_layer import MoELayer

        owner = _Owner().cuda()
        policy = _recompute_norm(owner)
        _install(owner, policy)
        mlp = Mock(spec=MoELayer)
        mlp.token_dispatcher = Mock()
        mlp.routed_experts_compute.side_effect = lambda x, probs: (x.square(), None)
        layer = SimpleNamespace(
            mlp=mlp,
            config=SimpleNamespace(moe_token_dispatcher_type="alltoall"),
            pre_mlp_layernorm_recompute=policy,
            _forward_mlp=owner.forward,
            init_backward_dw_wrapper=Mock(),
            backward_dw_wrapper=Mock(),
        )
        funcs, _ = build_transformer_layer_callables(layer)
        x = torch.randn(4, 16, device="cuda", requires_grad=True)
        normed = owner.norm(x)
        expected = normed.detach().square()
        node = SimpleNamespace(layer_state=SimpleNamespace(dispatched_probs=None))
        output = funcs[2](node, normed)
        assert normed.untyped_storage().nbytes() == 0
        torch.testing.assert_close(output, expected)
        output.sum().backward()
        assert normed.untyped_storage().nbytes() > 0

    def test_residual_checkpoint_bypasses_the_registered_norm_strategy(self):
        owner = _Owner().cuda()
        policy = _recompute_norm(owner)
        _install(owner, policy)
        x = torch.randn(8, 4, 16, device="cuda", requires_grad=True)
        manager = CheckpointWithoutOutputManager()
        out = CheckpointWithoutOutput(ckpt_manager=manager).checkpoint(owner.norm, x)
        assert policy._checkpoint is None
        result = owner._bda(out, x)
        manager.discard_all_outputs_and_register_unified_recompute(result)
        result.sum().backward()
        assert policy._checkpoint is None
        owner.norm(x)
        assert policy._checkpoint is not None  # the strategy applies again

    @pytest.mark.parametrize("separate_trigger", [False, True])
    def test_keyword_inputs_and_parallel_gradient_triggers(self, separate_trigger):
        class Branches(MegatronModule):
            def norm(self, *, inputs):
                x, scale = inputs
                return x * scale

            def branches(self, y):
                return {"unused": y.cos(), "used": y.square()}

            def combine(self, *, branches):
                return branches["used"]

            def forward(self, x):
                scale = x.sin()
                self.saved_output = self.norm(inputs=(x, scale))
                branches = self.branches(self.saved_output)
                return self.combine(branches=branches) + scale.square()

        owner = Branches(None)
        x = torch.randn(16, device="cuda", requires_grad=True)
        owner(x).sum().backward()
        expected = x.grad.clone()
        x.grad = None
        owner.register_activation_strategy(
            CheckpointWithoutOutputStrategy(
                region=owner.norm,
                release_event=owner.combine,
                release_on_exit=False,
                recompute_on=Event.exit(owner.branches) if separate_trigger else None,
            )
        )
        output = owner(x)
        assert owner.saved_output.untyped_storage().size() == 0
        output.sum().backward()
        torch.testing.assert_close(x.grad, expected, rtol=0, atol=0)

    def test_input_alias_keeps_storage_when_output_is_released(self):
        class Project(nn.Module):
            def forward(self, x):
                return x.square(), x.view_as(x)

        owner = _Owner()
        owner.project = Project()
        owner.consume = nn.Identity()
        policy = CheckpointWithoutOutputStrategy(owner.project, release_event=owner.consume)
        _install(owner, policy)
        x = torch.randn(16, device="cuda", requires_grad=True)
        expected = x.detach().clone()
        squared, alias = owner.project(x)
        result = owner.consume(squared * alias)
        assert squared.untyped_storage().size() == 0
        torch.testing.assert_close(alias, expected)
        result.sum().backward()
        torch.testing.assert_close(x.grad, 3 * expected.square())

    def test_checkpoint_with_tensor_kwargs_matches(self):
        class KwOwner(MegatronModule):
            def __init__(self):
                super().__init__(_Config())
                self.linear = nn.Linear(16, 16)
                self.calls = 0

            pg_collection = SimpleNamespace(tp=None)

            def _branch(self, x, *, scale, mode):
                self.calls += 1
                assert mode == "mul"
                return self.linear(x) * scale

            def forward(self, x, scale):
                return self._branch(x, scale=scale, mode="mul")

        torch.manual_seed(0)
        owner = KwOwner().cuda()
        x = torch.randn(4, 16, device="cuda", requires_grad=True)
        scale = torch.randn(4, 16, device="cuda", requires_grad=True)
        owner(x, scale).sum().backward()
        ref = (x.grad.clone(), scale.grad.clone(), owner.linear.weight.grad.clone())
        x.grad = scale.grad = owner.linear.weight.grad = owner.linear.bias.grad = None

        owner.calls = 0
        _install(owner, CheckpointStrategy(owner._branch))
        owner(x, scale).sum().backward()
        assert owner.calls == 2
        assert torch.equal(x.grad, ref[0])
        assert torch.equal(scale.grad, ref[1])
        assert torch.equal(owner.linear.weight.grad, ref[2])


class _Config:
    fp8 = fp4 = None


class _Layer(MegatronModule):
    """A Megatron module that declares its strategies instead of installing them."""

    def __init__(self, recompute: bool):
        super().__init__(_Config())
        self.recompute = recompute
        self.linear = nn.Linear(16, 16)

    def activation_strategies(self):
        if self.recompute:
            self.linear_recompute = self.register_activation_strategy(
                CheckpointStrategy(self.linear)
            )

    def forward(self, x):
        return self.linear(x)


class _Subclass(_Layer):

    def __init__(self, recompute: bool):
        super().__init__(recompute)
        self.extra = nn.Identity()

    def activation_strategies(self):
        super().activation_strategies()
        assert self._activation_strategies.by_region[self.linear] is self.linear_recompute
        self.unregistered = CheckpointStrategy(self.extra)
        self.register_activation_strategy(CheckpointStrategy(self.extra))


class _StandIn(_Layer):
    """Builds only part of the layer, bypassing ``_Layer.__init__``."""

    def __init__(self):
        MegatronModule.__init__(self, _Config())
        self.recompute = True
        self.linear = nn.Linear(16, 16)


class TestMegatronModuleInstall:
    def test_default_module_installs_nothing(self):
        module = MegatronModule(_Config())
        assert installed_strategies(module) == {}

    def test_strategies_install_after_construction(self):
        layer = _Layer(recompute=True)
        assert has_strategy(layer, layer.linear, CheckpointStrategy)
        assert installed_strategies(_Layer(recompute=False)) == {}

    def test_subclass_inherits_strategies(self):
        layer = _Subclass(recompute=True)
        assert runtime_module.installed_strategy(layer, layer.linear) is layer.linear_recompute
        extra = runtime_module.installed_strategy(layer, layer.extra)
        assert isinstance(extra, CheckpointStrategy) and extra is not layer.unregistered

    def test_stand_in_that_bypasses_the_constructor_gets_none(self):
        assert installed_strategies(_StandIn()) == {}
