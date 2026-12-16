# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""OptimizerConfig.use_flat_bucket_adam: one flat Adam launch per bucket shard.

The flat path must be bitwise equal to the default distributed-optimizer path (FP32 grad copy,
grad norm, clip scaling, Transformer Engine FusedAdam, param copy): params, main params, Adam
moments and grad norms after several steps, with and without clipping, with several buckets
and two param groups, and after an optimizer state_dict round trip.
"""

import pytest
import torch

from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.models.mimo.optimizer import MimoOptimizer, ModuleOptimizerInfo
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.optimizer.clip_grads import clip_grad_by_total_norm_fp32
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.transformer import TransformerConfig
from tests.unit_tests.test_utilities import Utils

try:
    from transformer_engine.pytorch.optimizers import multi_tensor_adam_flat  # noqa: F401

    HAVE_FLAT_ADAM = True
except ImportError:
    HAVE_FLAT_ADAM = False

pytestmark = pytest.mark.skipif(
    not HAVE_FLAT_ADAM, reason="Transformer Engine multi_tensor_adam_flat is required"
)


class _Net(torch.nn.Module):
    """Params whose sizes are not multiples of 4 (vectors cut by param boundaries), plus 1-D
    params in the no-weight-decay group."""

    def __init__(self):
        super().__init__()
        self.fc1 = torch.nn.Linear(37, 130)
        self.norm = torch.nn.LayerNorm(130)
        self.fc2 = torch.nn.Linear(130, 61)
        self.fc3 = torch.nn.Linear(61, 9)

    def forward(self, x):
        return self.fc3(torch.relu(self.fc2(self.norm(torch.relu(self.fc1(x))))))

    @staticmethod
    def make_input(generator):
        return torch.randn(16, 37, device='cuda', generator=generator).bfloat16()


class _EmbeddingNet(torch.nn.Module):
    """A word embedding (tagged like LanguageModule tags it) whose rows start below the
    embedding_min_norm threshold, so the post-step row rescaling changes the main params."""

    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(53, 24)
        with torch.no_grad():
            self.embedding.weight.mul_(0.01)
        self.embedding.weight.is_word_embedding_parameter = True
        self.fc = torch.nn.Linear(24, 11)

    def forward(self, tokens):
        return self.fc(self.embedding(tokens))

    @staticmethod
    def make_input(generator):
        return torch.randint(0, 53, (16, 5), device='cuda', generator=generator)


def _build(use_flat_bucket_adam, clip_grad, bucket_size, net_cls=_Net, **config_kwargs):
    torch.manual_seed(1234)
    model = net_cls().bfloat16().cuda()
    # DDP uses a single bucket unless the grad reduce is overlapped.
    ddp_config = DistributedDataParallelConfig(
        use_distributed_optimizer=True,
        bucket_size=bucket_size,
        overlap_grad_reduce=bucket_size is not None,
        overlap_param_gather=False,
    )
    model = DistributedDataParallel(
        TransformerConfig(num_attention_heads=1, num_layers=1), ddp_config, model
    )
    optimizer_config = OptimizerConfig(
        optimizer='adam',
        lr=1e-2,
        weight_decay=0.1,
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_eps=1e-5,
        bf16=True,
        use_distributed_optimizer=True,
        clip_grad=clip_grad,
        use_flat_bucket_adam=use_flat_bucket_adam,
        **config_kwargs,
    )
    optimizer = get_megatron_optimizer(optimizer_config, [model])
    return model, optimizer


def _train(model, optimizer, steps, loss_scale, first_step=0):
    grad_norms = []
    for step in range(first_step, first_step + steps):
        generator = torch.Generator(device='cuda').manual_seed(100 * step + Utils.rank)
        x = model.module.make_input(generator)
        model.zero_grad_buffer()
        optimizer.zero_grad()
        loss = model(x).float().pow(2).mean() * loss_scale
        loss.backward()
        model.finish_grad_sync()
        update_successful, grad_norm, _ = optimizer.step()
        assert update_successful
        grad_norms.append(float(grad_norm))
    return grad_norms


def _bits(tensor):
    return tensor.detach().view({4: torch.int32, 2: torch.int16}[tensor.element_size()])


def _dist_optimizers(optimizer):
    optimizers = getattr(optimizer, 'chained_optimizers', [optimizer])
    assert all(isinstance(o, DistributedOptimizer) for o in optimizers)
    return optimizers


def _assert_bitwise_equal(ref_model, ref_optimizer, model, optimizer):
    for (name, ref_param), (_, param) in zip(
        ref_model.named_parameters(), model.named_parameters()
    ):
        assert torch.equal(_bits(ref_param), _bits(param)), name
    for ref_opt, opt in zip(_dist_optimizers(ref_optimizer), _dist_optimizers(optimizer)):
        for ref_group, group in zip(ref_opt.optimizer.param_groups, opt.optimizer.param_groups):
            assert ref_group['step'] == group['step']
            for ref_main, main in zip(ref_group['params'], group['params']):
                assert torch.equal(_bits(ref_main), _bits(main))
                for key in ('exp_avg', 'exp_avg_sq'):
                    assert torch.equal(
                        _bits(ref_opt.optimizer.state[ref_main][key]),
                        _bits(opt.optimizer.state[main][key]),
                    ), key


@pytest.fixture
def model_parallel():
    Utils.initialize_model_parallel()
    yield
    Utils.destroy_model_parallel()


@pytest.mark.parametrize("clip_grad", [1.0, 0.0])
def test_flat_bucket_adam_through_mimo_optimizer(model_parallel):
    # MimoOptimizer clips with the global norm itself; the clip must reach the flat path through
    # the optimizer's clip hook, so the result equals the default path.
    def wrap(optimizer):
        info = ModuleOptimizerInfo(
            optimizer=optimizer, grid=None, pg_collection=None, is_active=True
        )
        return MimoOptimizer({"llm": info}, optimizer.config)

    ref_model, ref_optimizer = _build(False, 1.0, None)
    model, optimizer = _build(True, 1.0, None)
    ref_norms = _train(ref_model, wrap(ref_optimizer), steps=2, loss_scale=1000.0)
    norms = _train(model, wrap(optimizer), steps=2, loss_scale=1000.0)
    assert ref_norms == norms
    _assert_bitwise_equal(ref_model, ref_optimizer, model, optimizer)


def test_flat_bucket_adam_offload_restore(model_parallel):
    # offload_to_cpu must release the flat FP32 main-param and moment buffers (RL inference needs
    # the memory), and restore_from_cpu must bring them back unchanged.
    ref_model, ref_optimizer = _build(False, 1.0, None)
    model, optimizer = _build(True, 1.0, None)
    for m, o in ((ref_model, ref_optimizer), (model, optimizer)):
        _train(m, o, steps=2, loss_scale=1000.0)
    flat_bytes = sum(
        3 * flat_bucket.main_param.numel() * 4
        for opt in _dist_optimizers(optimizer)
        for flat_bucket in opt._flat_adam_buckets
    )
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_allocated()
    optimizer.offload_to_cpu()
    torch.cuda.synchronize()
    assert allocated - torch.cuda.memory_allocated() >= flat_bytes
    optimizer.restore_from_cpu()
    _assert_bitwise_equal(ref_model, ref_optimizer, model, optimizer)
    for m, o in ((ref_model, ref_optimizer), (model, optimizer)):
        _train(m, o, steps=2, loss_scale=1000.0, first_step=2)
    _assert_bitwise_equal(ref_model, ref_optimizer, model, optimizer)


@pytest.mark.parametrize("bucket_size", [None, 2000])
def test_flat_bucket_adam_matches_default_path(model_parallel, clip_grad, bucket_size):
    ref_model, ref_optimizer = _build(False, clip_grad, bucket_size)
    model, optimizer = _build(True, clip_grad, bucket_size)

    flat_optimizers = _dist_optimizers(optimizer)
    assert all(o._use_flat_bucket_adam for o in flat_optimizers)
    assert len(flat_optimizers[0].optimizer.param_groups) == 2
    if bucket_size is not None:
        assert sum(len(o._flat_adam_buckets) for o in flat_optimizers) > 1
    # Main params and moments live in the flat shard buffers.
    for opt in flat_optimizers:
        for flat_bucket in opt._flat_adam_buckets:
            for main_param, start, end in flat_bucket.main_params:
                assert main_param.data_ptr() == flat_bucket.main_param[start:end].data_ptr()

    # A large loss scale makes the grad norm exceed clip_grad, so the grads are clipped.
    ref_norms = _train(ref_model, ref_optimizer, steps=3, loss_scale=1000.0)
    norms = _train(model, optimizer, steps=3, loss_scale=1000.0)
    if clip_grad > 0.0:
        assert min(ref_norms) > clip_grad
    assert ref_norms == norms
    _assert_bitwise_equal(ref_model, ref_optimizer, model, optimizer)
    # The default path's FP32 grads are not created.
    for opt in flat_optimizers:
        for group in opt.optimizer.param_groups:
            assert all(main_param.grad is None for main_param in group['params'])


def test_flat_bucket_adam_state_dict_roundtrip(model_parallel):
    ref_model, ref_optimizer = _build(False, 1.0, 2000)
    model, optimizer = _build(True, 1.0, 2000)
    _train(ref_model, ref_optimizer, steps=2, loss_scale=1000.0)
    _train(model, optimizer, steps=2, loss_scale=1000.0)

    # DistributedOptimizer.load_state_dict replaces the inner optimizer's moment tensors; they
    # must be copied back into the flat buffers before the next step.
    for opt in _dist_optimizers(ref_optimizer) + _dist_optimizers(optimizer):
        opt.load_state_dict(opt.state_dict())
    for opt in _dist_optimizers(optimizer):
        main_param = opt.optimizer.param_groups[0]['params'][0]
        flat_bucket = opt._flat_adam_buckets[0]
        assert opt.optimizer.state[main_param]['exp_avg'].data_ptr() not in [
            flat_bucket.exp_avg[start:end].data_ptr() for _, start, end in flat_bucket.main_params
        ]

    _train(ref_model, ref_optimizer, steps=2, loss_scale=1000.0, first_step=2)
    _train(model, optimizer, steps=2, loss_scale=1000.0, first_step=2)
    _assert_bitwise_equal(ref_model, ref_optimizer, model, optimizer)


def test_flat_bucket_adam_offload_after_load_state_dict(model_parallel):
    # Offloading before the first step after load_state_dict must keep the loaded (nonzero)
    # moments instead of rebinding the stale flat-buffer views.
    ref_model, ref_optimizer = _build(False, 1.0, None)
    model, optimizer = _build(True, 1.0, None)
    for m, o in ((ref_model, ref_optimizer), (model, optimizer)):
        _train(m, o, steps=2, loss_scale=1000.0)
    for opt in _dist_optimizers(ref_optimizer) + _dist_optimizers(optimizer):
        opt.load_state_dict(opt.state_dict())
    optimizer.offload_to_cpu()
    optimizer.restore_from_cpu()
    for m, o in ((ref_model, ref_optimizer), (model, optimizer)):
        _train(m, o, steps=2, loss_scale=1000.0, first_step=2)
    _assert_bitwise_equal(ref_model, ref_optimizer, model, optimizer)


def test_flat_bucket_adam_rejects_clip_outside_optimizer(model_parallel):
    # A clip that bypasses the optimizer's clip hook (here a direct clip_grad_by_total_norm_fp32
    # call on the main params, as a custom training loop might do) finds no FP32 main grads; the
    # step must fail instead of applying an unclipped update.
    model, optimizer = _build(True, 1.0, None)
    x = torch.randn(16, 37, device='cuda').bfloat16()
    model.zero_grad_buffer()
    optimizer.zero_grad()
    (model(x).float().pow(2).mean() * 1000.0).backward()
    model.finish_grad_sync()
    assert not optimizer.prepare_grads()
    grad_norm = optimizer.get_grad_norm()
    for opt in _dist_optimizers(optimizer):
        clip_grad_by_total_norm_fp32(opt.get_parameters(), 1.0, grad_norm)
    with pytest.raises(RuntimeError, match="use_flat_bucket_adam"):
        optimizer.step_with_ready_grads()


@pytest.mark.parametrize("bucket_size", [None, 2000])
def test_flat_bucket_adam_embedding_min_norm(model_parallel, bucket_size):
    # embedding_min_norm rescales rows of the FP32 word-embedding main params after the Adam
    # update (DistributedOptimizer._post_optimizer_step); the flat path must run it and re-stage
    # the rescaled shard into the param buffer, like the default path's main-to-model copy.
    kwargs = dict(net_cls=_EmbeddingNet, embedding_min_norm=0.5)
    ref_model, ref_optimizer = _build(False, 1.0, bucket_size, **kwargs)
    model, optimizer = _build(True, 1.0, bucket_size, **kwargs)
    assert all(o._use_flat_bucket_adam for o in _dist_optimizers(optimizer))
    assert any(
        o._param_norm_plan is not None and o._param_norm_plan.entries
        for o in _dist_optimizers(optimizer)
    )

    ref_norms = _train(ref_model, ref_optimizer, steps=3, loss_scale=1000.0)
    norms = _train(model, optimizer, steps=3, loss_scale=1000.0)
    assert ref_norms == norms
    _assert_bitwise_equal(ref_model, ref_optimizer, model, optimizer)
    # The rescaling did happen: every embedding row is at or above the threshold.
    weight = model.module.embedding.weight.float()
    assert bool((weight.norm(dim=1) >= 0.5 * 0.99).all())
    for ref_opt, opt in zip(_dist_optimizers(ref_optimizer), _dist_optimizers(optimizer)):
        ref_stats = ref_opt._consume_embedding_min_norm_stats()
        stats = opt._consume_embedding_min_norm_stats()
        assert (ref_stats is None) == (stats is None)
        if stats is not None:
            assert torch.equal(ref_stats, stats)
            assert stats[0] > 0


@pytest.mark.parametrize(
    "config_kwargs",
    [
        dict(use_distributed_optimizer=False),
        # Separate DSA indexer clipping bypasses the clip hook the flat path relies on.
        dict(use_distributed_optimizer=True, dsa_indexer_clip_grad=1.0),
        # The flat kernel rounds the 16-bit params to nearest.
        dict(use_distributed_optimizer=True, main_params_rounding='stochastic'),
    ],
)
def test_flat_bucket_adam_rejects_unsupported_config(config_kwargs):
    with pytest.raises(ValueError, match="use_flat_bucket_adam"):
        OptimizerConfig(
            optimizer='adam', bf16=True, use_flat_bucket_adam=True, **config_kwargs
        ).validate()
