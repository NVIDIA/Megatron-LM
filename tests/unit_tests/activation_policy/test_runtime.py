# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Unit tests for the activation-strategy runtime on a small owner module."""

import copy
import weakref
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from megatron.core.activation_policy import (
    ActivationStrategy,
    CheckpointWithoutOutputStrategy,
    CheckpointWithOutputStrategy,
    apply_checkpoint_strategies,
)
from megatron.core.ops.norm.torch_norm import WrappedTorchNorm
from megatron.core.tensor_parallel.random import (
    CheckpointWithoutOutput,
    CheckpointWithoutOutputManager,
    initialize_rng_tracker,
)
from megatron.core.transformer.module import MegatronModule


class _ResidualAdd(nn.Module):
    def forward(self, branch, residual):
        return branch + residual


class _Owner(MegatronModule):
    """norm -> linear branch -> residual add, the shape of a transformer sub-block."""

    def __init__(self, hidden=16):
        super().__init__(_Config())
        self.pg_collection = SimpleNamespace(tp=None)
        self.norm = nn.LayerNorm(hidden)
        self.linear = nn.Linear(hidden, hidden)
        self.residual_add = _ResidualAdd()

    def forward(self, x):
        normed = self.norm(x)
        branch = self.linear(normed)
        return self.residual_add(branch, x)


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


def _install_norm(owner):
    policy = CheckpointWithoutOutputStrategy(exit_event=owner.residual_add)
    assert apply_checkpoint_strategies(strategies=policy, module=owner.norm) is policy
    return policy


class TestInstall:
    def test_plain_function_accepts_a_custom_strategy(self):
        class DoubleOutput(ActivationStrategy):
            def wrap_function(self, function, add_cleanup):
                return lambda *args, **kwargs: 2 * function(*args, **kwargs)

        policy = DoubleOutput()
        wrapped = policy.bind_function(torch.add)
        x = torch.tensor(3)
        assert wrapped(x, other=x).item() == 12
        policy.detach()
        assert wrapped(x, other=x).item() == 6
        with pytest.raises(TypeError, match="module hooks"):
            policy.bind_function(nn.Identity())

    def test_function_binding_release_and_detach(self):
        class Owner(nn.Module):
            def __init__(self):
                super().__init__()
                self.consumer = nn.Identity()
                self.calls = []

            def produce(self, x, *, scale):
                self.calls.append(torch.is_grad_enabled())
                return x * scale

        owner = Owner()
        policy = CheckpointWithoutOutputStrategy(exit_event=owner.consumer)
        original = owner.produce
        owner.produce = policy.bind_function(original, enabled=lambda: owner.training)
        x = torch.tensor(2.0, requires_grad=True)
        scale = torch.tensor(3.0, requires_grad=True)
        value = owner.produce(x, scale=scale)
        out = owner.consumer(value.square())
        assert value.untyped_storage().nbytes() == 0
        out.backward()
        assert owner.calls == [False, True]
        assert (x.grad.item(), scale.grad.item()) == (36, 24)

        owner.eval()
        owner.produce(x, scale=scale)
        assert owner.calls[-1] is True
        owner.train()
        stale = owner.produce
        policy.detach()
        owner.produce = policy.bind_function(original)
        stale(x, scale=scale)
        assert owner.calls[-1] is True
        owner.produce(x, scale=scale)
        assert owner.calls[-1] is False
        policy.detach()
        assert not policy._pending

    @pytest.mark.parametrize("branch", [0, 1])
    def test_multi_output_consumer_can_rebuild_on_either_branch(self, branch):
        consumer = nn.Identity()
        produce = CheckpointWithoutOutputStrategy(exit_event=consumer).bind_function(torch.sin)
        x = torch.rand(3, requires_grad=True)
        output = produce(x)
        branches = consumer((output.square(), output.square()))
        assert output.untyped_storage().nbytes() == 0
        branches[branch].sum().backward()
        torch.testing.assert_close(x.grad, 2 * x.sin() * x.cos())

    def test_next_checkpoint_rejects_a_missing_release(self):
        owner = _Owner()
        policy = _install_norm(owner)
        x = torch.randn(2, 16, requires_grad=True)
        owner.norm(x)  # Skip the consumer that would release this output.
        with pytest.raises(RuntimeError, match="previous output was released"):
            owner.norm(x)
        policy.detach()

    @pytest.mark.parametrize("scale_first", [True, False])
    def test_output_policy_can_share_a_module_with_recompute(self, scale_first):
        class ScaleOutput(ActivationStrategy):
            def register_hooks(self, module, add_cleanup):
                hook = module.register_forward_hook(lambda _, args, output: 2 * output)
                add_cleanup(hook.remove)

        module = nn.Linear(3, 2, bias=False)
        scale = ScaleOutput()
        checkpoint = CheckpointWithOutputStrategy()
        policies = [scale, checkpoint] if scale_first else [checkpoint, scale]
        assert apply_checkpoint_strategies(strategies=policies, module=module) is policies

        x = torch.ones(1, 3, requires_grad=True)
        with torch.no_grad():
            torch.testing.assert_close(module(x), 2 * module.weight.sum(dim=1)[None])
        module(x).sum().backward()
        torch.testing.assert_close(x.grad, 2 * module.weight.sum(dim=0, keepdim=True))
        scale.detach()
        assert not module._forward_pre_hooks and not module._forward_hooks
        torch.testing.assert_close(module(x), module.weight.sum(dim=1)[None])

    def test_local_graph_replay_skips_captured_policy_hooks(self):
        from megatron.core.transformer.cuda_graphs import CudaGraphManager

        norm, consumer = nn.LayerNorm(4), nn.Linear(4, 4)
        apply_checkpoint_strategies(
            module=norm, strategies=CheckpointWithoutOutputStrategy(enter_event=consumer)
        )
        for module in (norm, consumer):
            CudaGraphManager.call_ddp_preforward_hook(None, module)
        consumer.register_forward_pre_hook(lambda module, args: None)
        with pytest.raises(AssertionError, match="user registered pre-forward hooks"):
            CudaGraphManager.call_ddp_preforward_hook(None, consumer)

    def test_partial_hook_installation_rolls_back(self):
        class FailingPolicy(ActivationStrategy):
            def register_hooks(self, module, add_cleanup):
                hook = module.register_forward_hook(lambda _, args, output: 2 * output)
                add_cleanup(hook.remove)
                raise RuntimeError("setup failed")

        module = nn.Identity()
        checkpoint = CheckpointWithOutputStrategy()
        policies = [checkpoint, FailingPolicy()]
        for _ in range(2):
            with pytest.raises(RuntimeError, match="setup failed"):
                apply_checkpoint_strategies(strategies=policies, module=module)
            assert not module._forward_pre_hooks and not module._forward_hooks

    def test_without_strategies_nothing_is_hooked(self):
        owner = _Owner()
        x = torch.randn(2, 16)
        torch.testing.assert_close(owner(x), owner.linear(owner.norm(x)) + x)
        assert not hasattr(owner.norm, "checkpoint_without_output_strategy")
        assert not owner.residual_add._forward_hooks and "_call_impl" not in vars(owner.norm)

    def test_release_hook_requires_a_module(self):
        with pytest.raises(TypeError, match="torch.nn.Module"):
            CheckpointWithoutOutputStrategy(nn.Identity(), exit_event=_Owner().forward)

    def test_install_selects_a_callable_without_replacing_module_dispatch(self):
        owner = _Owner()
        norm, linear = owner.norm, owner.linear
        keys = tuple(owner.state_dict())
        policy = _install_norm(owner)
        assert not hasattr(owner.norm, "checkpoint_without_output_strategy")
        assert owner.norm is norm
        assert dict(owner.named_children())["norm"] is owner.norm
        assert dict(owner.named_modules())["norm"] is owner.norm
        assert list(owner.norm.modules()) == [owner.norm]
        assert owner.norm.eval() is owner.norm and not norm.training
        assert owner.norm.train() is owner.norm and norm.training
        assert owner.norm.apply(lambda _: None) is owner.norm
        assert tuple(owner.state_dict()) == keys
        assert isinstance(owner.norm, nn.LayerNorm)
        assert "_call_impl" not in vars(owner.norm) and "forward" in vars(owner.norm)
        assert owner.linear is linear
        owner.norm.backend_option = 17
        assert norm.backend_option == 17
        del owner.norm.backend_option
        assert not hasattr(norm, "backend_option")
        policy.detach()
        assert owner.norm is norm
        assert not hasattr(owner.norm, "checkpoint_without_output_strategy")

    def test_region_roundtrips_checkpoints_with_an_unwrapped_model(self):
        plain = _Owner()
        plain.linear = nn.Sequential(nn.Linear(16, 16), nn.BatchNorm1d(16))
        wrapped = copy.deepcopy(plain)
        CheckpointWithOutputStrategy(wrapped.linear)

        with torch.no_grad():
            plain.linear[0].weight.fill_(3)
            plain.linear[1].running_mean.fill_(5)
        state = plain.state_dict()
        loaded_modules = []
        backend = wrapped.linear
        backend.register_load_state_dict_post_hook(
            lambda module, keys: loaded_modules.append(module)
        )
        wrapped.load_state_dict(state, strict=True)
        assert len(loaded_modules) == 1 and loaded_modules[0] is backend
        saved = wrapped.state_dict()
        assert saved.keys() == state.keys()
        assert saved._metadata == state._metadata
        assert dict(wrapped.named_parameters()).keys() == dict(plain.named_parameters()).keys()
        assert dict(wrapped.named_buffers()).keys() == dict(plain.named_buffers()).keys()
        for name in state:
            torch.testing.assert_close(saved[name], state[name])
        plain.load_state_dict(saved, strict=True)
        del saved["linear.1.num_batches_tracked"]
        with pytest.raises(RuntimeError, match=r"linear\.1\.num_batches_tracked"):
            wrapped.load_state_dict(saved, strict=True)

    @pytest.mark.parametrize("normalization", ["LayerNorm", "RMSNorm"])
    @pytest.mark.parametrize("backend", ["torch", "te"])
    def test_norm_policy_applies_to_module_aliases(self, backend, normalization):
        config = SimpleNamespace(
            normalization=normalization,
            layernorm_zero_centered_gamma=False,
            persist_layer_norm=False,
            sequence_parallel=False,
            memory_efficient_layer_norm=False,
            fused_residual_rmsnorm=False,
            params_dtype=torch.float32,
            use_cpu_initialization=True,
        )
        factory = WrappedTorchNorm
        device = "cpu"
        if backend == "te":
            pytest.importorskip("transformer_engine.pytorch")
            from megatron.core.extensions.transformer_engine import TENorm

            factory = TENorm
            device = "cuda"

        owner = _Owner()
        child = owner.norm = factory(config=config, hidden_size=16, eps=1e-5).to(device)
        x = torch.randn(4, 16, device=device, requires_grad=True)
        expected = child(x)
        keys = tuple(owner.state_dict())
        policy = _install_norm(owner)
        assert owner.norm is child
        assert tuple(owner.state_dict()) == keys
        actual = child(x)
        assert policy._pending
        torch.testing.assert_close(actual, expected)
        policy.detach()
        assert not hasattr(child, "checkpoint_without_output_strategy")

    def test_install_and_uninstall_preserve_custom_dispatch(self):
        owner = _Owner()
        patched = owner.norm._call_impl
        owner.norm._call_impl = patched
        policy = _install_norm(owner)
        assert owner.norm.__dict__["_call_impl"] is patched
        policy.detach()
        assert owner.norm.__dict__["_call_impl"] is patched

    def test_each_strategy_type_has_one_handle(self):
        owner = _Owner()
        norm_policy = _install_norm(owner)
        with pytest.raises(ValueError, match="already has a recompute policy"):
            CheckpointWithOutputStrategy(owner.norm)
        norm_policy.detach()
        other = CheckpointWithOutputStrategy(owner.norm)
        assert "forward" in vars(owner.norm)
        other.detach()
        assert "forward" not in vars(owner.norm)

    def test_removing_a_strategy_preserves_other_regions(self):
        owner = _Owner()
        original_norm, original_linear = owner.norm, owner.linear
        policy = _install_norm(owner)
        CheckpointWithOutputStrategy(owner.linear)
        policy.detach()
        assert not owner.residual_add._forward_hooks
        assert owner.norm is original_norm
        assert owner.linear is original_linear
        assert "forward" in vars(owner.linear)

    def test_shared_release_event_survives_unwrapping_one_region(self):
        owner = _Owner()
        first = _install_norm(owner)
        second = CheckpointWithoutOutputStrategy(owner.linear, exit_event=owner.residual_add)
        first.clear_output = Mock()
        second.clear_output = Mock()

        first.detach()
        value = torch.ones(1)
        output = owner.residual_add(value, value)
        first.clear_output.assert_not_called()
        second.clear_output.assert_called_once_with(output)
        second.detach()
        assert not owner.residual_add._forward_hooks

    def test_release_hook_observes_prior_output_hook(self):
        owner = _Owner()
        policy = _install_norm(owner)
        stage = nn.Identity()
        stage.register_forward_hook(lambda module, args, out: out + 1)
        policy._set_release_hook(stage, on_exit=True)
        policy.clear_output = Mock()
        output = stage(torch.ones(1))
        policy.clear_output.assert_called_once_with(output)

    def test_schedule_stage_hook_lifetime(self):
        owner = _Owner()
        policy = _install_norm(owner)
        stage = nn.Identity()
        policy._set_release_hook(stage, on_exit=True)
        stage_ref = weakref.ref(stage)
        del stage
        assert stage_ref() is None

        stage = nn.Identity()
        policy._set_release_hook(stage, on_exit=True)
        policy.clear_output = Mock()
        policy.detach()
        stage(torch.ones(1))
        policy.clear_output.assert_not_called()

    def test_amending_a_module_event_replaces_its_output_selector(self):
        owner = _Owner()
        policy = CheckpointWithoutOutputStrategy(owner.norm, exit_event=owner.linear)
        policy._set_release_hook(
            owner.residual_add, on_exit=True, selector=lambda result: result[0]
        )
        policy._set_release_hook(
            owner.residual_add, on_exit=True, selector=lambda result: result[1]
        )

        triggers = []
        policy.clear_output = triggers.append
        branch = torch.tensor([2.0, 5.0])
        owner.residual_add(branch, torch.zeros_like(branch))
        assert triggers == [5.0]


def test_mlp_replay_preserves_parameter_outputs_and_hook_order():
    class Branch(nn.Linear):
        def forward(self, x):
            # Megatron linears can defer adding their bias to the caller.
            return torch.nn.functional.linear(x, self.weight), self.bias

    def transform_output(module, args, output):
        values, bias = output
        return values.sin(), bias

    plain = Branch(8, 8)
    plain.register_forward_pre_hook(lambda module, args: (2 * args[0],))
    plain.register_forward_hook(transform_output)
    hooked = copy.deepcopy(plain)
    policy = CheckpointWithOutputStrategy(hooked)
    value = torch.randn(3, 8)

    def run(branch):
        x = value.clone().requires_grad_()
        first, bias = branch(x)
        second, _ = branch(x * 2)
        result = first + second + bias
        result.sum().backward()
        assert branch.bias.is_leaf
        return result, x.grad, branch.weight.grad, branch.bias.grad

    for actual, expected in zip(run(hooked), run(plain)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    policy.detach()


def test_failed_forward_restores_grad_mode_and_allows_retry():
    class Branch(nn.Module):
        def forward(self, x, *, fail=False):
            if fail:
                raise ValueError("failed first pass")
            return x.square()

    module = Branch()
    CheckpointWithOutputStrategy(module)
    x = torch.randn(4, requires_grad=True)
    with pytest.raises(ValueError, match="failed first pass"):
        module(x, fail=True)
    assert torch.is_grad_enabled()
    module(x).sum().backward()
    torch.testing.assert_close(x.grad, 2 * x)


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
        if discard_output:
            CheckpointWithoutOutputStrategy(owner.linear, exit_event=owner.residual_add)
        else:
            CheckpointWithOutputStrategy(owner.linear)
        actual, actual_dx, actual_grads = _run(owner, x)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual_dx, dx)
        for name, grad in grads.items():
            torch.testing.assert_close(actual_grads[name], grad)

    def test_recompute_releases_output_and_matches(self):
        x = torch.randn(8, 4, 16, device="cuda")
        owner, (ref_out, ref_dx, ref_grads) = self._reference(x)

        _install_norm(owner)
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

    def test_fine_grained_expert_slot_releases_norm_after_compute(self):
        from megatron.core.models.common.fine_grained_callables import (
            build_transformer_layer_callables,
        )
        from megatron.core.transformer.moe.moe_layer import MoELayer

        owner = _Owner().cuda()
        policy = _install_norm(owner)
        mlp = Mock(spec=MoELayer)
        mlp.token_dispatcher = Mock()
        mlp.use_shared_expert = False
        mlp.route.return_value = (None, None)
        mlp.preprocess.side_effect = lambda x, *args, **kwargs: (x, None)
        mlp.routed_experts_compute.side_effect = lambda x, probs: (x.square(), None)
        layer = SimpleNamespace(
            mlp=mlp,
            config=SimpleNamespace(moe_token_dispatcher_type="alltoall"),
            pre_mlp_layernorm=owner.norm,
            pre_mlp_layernorm_recompute=policy,
            _forward_mlp=owner.forward,
            _forward_attention=lambda hidden_states, **_: (hidden_states, None),
            _pre_mlp_layernorm_returns_residual=False,
            offload_mlp_norm=False,
            init_backward_dw_wrapper=Mock(),
            backward_dw_wrapper=Mock(),
        )
        plans = [build_transformer_layer_callables(layer)[0] for _ in range(2)]
        nodes = [
            SimpleNamespace(
                layer_state=SimpleNamespace(dispatched_probs=None),
                chunk_state=Mock(),
                detach=torch.Tensor.detach,
            )
            for _ in plans
        ]
        xs = [torch.randn(4, 16, device="cuda", requires_grad=True) for _ in plans]
        results = []
        for plan, node, x in zip(plans, nodes, xs):
            value = plan[0](node, x)[0]
            expected = value.detach().square()
            # The schedule retains the previous stage's graph and passes a detached
            # tensor into the next stage. Release this output before starting the next plan.
            stage_input = value.detach().requires_grad_()
            result = plan[2](node, stage_input)
            torch.testing.assert_close(result, expected)
            assert value.untyped_storage().nbytes() == 0
            results.append((result, stage_input, value))

        for i, (result, stage_input, value) in reversed(list(enumerate(results))):
            result.sum().backward()
            assert value.untyped_storage().nbytes() > 0
            value.backward(stage_input.grad)
            assert torch.isfinite(xs[i].grad).all()

    def test_managed_norm_skips_its_checkpoint_and_preserves_other_observers(self):
        owner = _Owner().cuda()
        observed_grad_modes = []

        policy = _install_norm(owner)
        owner.norm.register_forward_hook(
            lambda module, args, output: observed_grad_modes.append(torch.is_grad_enabled())
        )
        x = torch.randn(8, 4, 16, device="cuda", requires_grad=True)
        manager = CheckpointWithoutOutputManager()
        out = CheckpointWithoutOutput(ckpt_manager=manager).checkpoint(owner.norm, x)
        assert not policy._pending
        assert observed_grad_modes == [False]
        result = owner.residual_add(out, x)
        manager.discard_all_outputs_and_register_unified_recompute(result)
        result.sum().backward()
        assert not policy._pending
        assert observed_grad_modes == [False, True]
        out = owner.norm(x)
        assert policy._pending  # the strategy applies again

    def test_keyword_inputs_and_parallel_gradient_triggers(self):
        class Norm(nn.Module):
            def forward(self, *, inputs):
                x, scale = inputs
                return x * scale

        class Branches(nn.Module):
            def forward(self, y):
                return {"unused": y.cos(), "used": y.square()}

        class Combine(nn.Module):
            def forward(self, *, branches):
                return branches["used"]

        class Owner(nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = Norm()
                self.branches = Branches()
                self.combine = Combine()

            def forward(self, x):
                scale = x.sin()
                self.saved_output = self.norm(inputs=(x, scale))
                branches = self.branches(self.saved_output)
                return self.combine(branches=branches) + scale.square()

        owner = Owner()
        x = torch.randn(16, device="cuda", requires_grad=True)
        owner(x).sum().backward()
        expected = x.grad.clone()
        x.grad = None
        CheckpointWithoutOutputStrategy(owner.norm, enter_event=owner.combine)
        output = owner(x)
        assert owner.saved_output.untyped_storage().size() == 0
        output.sum().backward()
        torch.testing.assert_close(x.grad, expected, rtol=0, atol=0)

    def test_input_alias_keeps_storage_when_output_is_released(self):

        class Project(MegatronModule):
            def forward(self, x):
                return x.square(), x.view_as(x)

        owner = _Owner()
        owner.project = Project(owner.config)
        owner.consume = nn.Identity()
        CheckpointWithoutOutputStrategy(owner.project, exit_event=owner.consume)
        x = torch.randn(16, device="cuda", requires_grad=True)
        expected = x.detach().clone()
        squared, alias = owner.project(x)
        result = owner.consume(squared * alias)
        assert squared.untyped_storage().size() == 0
        torch.testing.assert_close(alias, expected)
        result.sum().backward()
        torch.testing.assert_close(x.grad, 3 * expected.square())

    def test_checkpoint_with_tensor_kwargs_matches(self):

        class Branch(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(16, 16)
                self.calls = 0

            def forward(self, x, *, scale, region):
                self.calls += 1
                assert region == "mlp"
                return self.linear(x) * scale

        class KwOwner(MegatronModule):
            def __init__(self):
                super().__init__(_Config())
                self.branch = Branch()
                self.pg_collection = SimpleNamespace(tp=None)

            def forward(self, x, scale):
                return self.branch(x, scale=scale, region="mlp")

        torch.manual_seed(0)
        owner = KwOwner().cuda()
        x = torch.randn(4, 16, device="cuda", requires_grad=True)
        scale = torch.randn(4, 16, device="cuda", requires_grad=True)
        owner(x, scale).sum().backward()
        ref = (x.grad.clone(), scale.grad.clone(), owner.branch.linear.weight.grad.clone())
        x.grad = scale.grad = owner.branch.linear.weight.grad = owner.branch.linear.bias.grad = None

        owner.branch.calls = 0
        CheckpointWithOutputStrategy(owner.branch)
        owner(x, scale).sum().backward()
        assert owner.branch.calls == 2
        assert torch.equal(x.grad, ref[0])
        assert torch.equal(scale.grad, ref[1])
        assert torch.equal(owner.branch.linear.weight.grad, ref[2])


class _Config:
    fp8 = fp4 = None


def test_checkpoint_with_output_shards_and_restores_input(rng_tracker):
    from megatron.core import parallel_state
    from tests.unit_tests.test_utilities import Utils

    if Utils.world_size < 2:
        pytest.skip("requires two TP ranks")
    Utils.initialize_model_parallel(tensor_model_parallel_size=2)
    try:
        layer = nn.Linear(8, 8, bias=False, device="cuda")
        x = torch.randn(4, 8, device="cuda", requires_grad=True)
        group = parallel_state.get_tensor_model_parallel_group()
        torch.distributed.broadcast(x.detach(), group_src=0, group=group)
        reference = x.detach().clone().requires_grad_(True)
        layer(reference).sum().backward()
        dw = layer.weight.grad.clone()
        layer.zero_grad()
        apply_checkpoint_strategies(
            module=layer,
            strategies=CheckpointWithOutputStrategy(
                distribute_saved_activations=True, tp_group=group
            ),
        )
        output = layer(x)
        assert x.numel() == reference.numel() // 2
        output.sum().backward()
        torch.testing.assert_close(x, reference)
        torch.testing.assert_close(x.grad, reference.grad)
        torch.testing.assert_close(layer.weight.grad, dw)
    finally:
        Utils.destroy_model_parallel()
