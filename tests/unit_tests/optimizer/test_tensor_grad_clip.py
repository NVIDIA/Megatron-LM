# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Per-tensor gradient clipping: norms of sharded tensors and the clipper's checkpoint state.

A fixed logical model with fixed logical gradients is spread over the ranks the way the
layer-wise path spreads it: tensor- and GTP-parallel shards of the emerging optimizer's
matrices, each with one data-parallel owner, beside a parameter of the scalar optimizer. One
matrix is a fused attention weight, which the clip takes as three tensors: its query, its key
and its value rows.

Every assertion is on values gathered from all ranks, so the ranks of a world fail or pass
together and stay in step.
"""

import pytest
import torch

import megatron.core.optimizer as optimizer_factory
from megatron.core.dist_checkpointing import load, save
from megatron.core.models.mimo.optimizer import MimoOptimizer, ModuleOptimizerInfo
from megatron.core.optimizer import HAVE_EMERGING_OPTIMIZERS, OptimizerConfig
from megatron.core.optimizer.layer_wise_optimizer import is_managed_by_layer_wise_optimizer
from megatron.core.optimizer.optimizer import ChainedOptimizer
from megatron.core.optimizer.tensor_grad_clip import TensorGradClipper, tag_tensors_for_grad_clip
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.utils import get_pg_rank, get_pg_size
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.optimizer.test_grad_norm_gtp_invariance import _ParametersOnlyOptimizer
from tests.unit_tests.test_utilities import Utils

ROWS, COLUMNS = 12, 4
# One logical [ROWS, COLUMNS] tensor each: (expert, TP-sharded columns, GTP-sharded rows). The
# last one stands for the scalar optimizer's parameters, which the clip does not cover.
# Tensor 0 is a fused attention weight, laid out as a ColumnParallelLinear has it: TP shards its
# rows, ROWS per TP rank (three query groups of two query rows, a key row and a value row), and
# a GTP shard (six rows) ends inside the middle group.
TENSORS = (
    (False, True, True),
    (False, True, True),
    (False, False, True),
    (False, False, False),
    (True, False, True),
    (True, False, False),
    (False, False, True),
)
OTHER = len(TENSORS) - 1
QKV_SHAPES = [2, 1, 1]
# What the clip tells apart, in its order: the three parts of tensor 0, then the other tensors.
NUM_UNITS = len(TENSORS) + len(QKV_SHAPES) - 1
# Spiked in the spike test: the key rows of the fused weight, an expert matrix, the uncovered one.
SPIKED = (1, 6, NUM_UNITS - 1)
CONFIG = OptimizerConfig()


def _units(index, tp_size=1):
    """Per row of logical tensor ``index``, which of the NUM_UNITS it belongs to."""
    if index == 0:
        return torch.tensor([0, 0, 1, 2]).repeat(tp_size * ROWS // sum(QKV_SHAPES))
    return torch.full((ROWS,), index + len(QKV_SHAPES) - 1)


@pytest.fixture(autouse=True)
def _destroy_model_parallel():
    yield
    Utils.destroy_model_parallel()


class _WholeOptimizer(_ParametersOnlyOptimizer):
    """Leaf whose parameters are whole shards, as a LayerWise child holds them."""

    is_stub_optimizer = False

    def sharded_state_dict(self, model_sharded_state_dict, is_loading=False, metadata=None):
        return {'optimizer': {'param_groups': [{'lr': 1.0}]}}


def _full_grad(index, tp_size=1):
    """The whole gradient of logical tensor ``index``, identical on every rank.

    The even columns are 1.0, so the first element of every shard is 1.0: after a clip it reads
    the coefficient that the rank applied.
    """
    generator = torch.Generator().manual_seed(20261118 + index)
    grad = torch.randn(ROWS * (tp_size if index == 0 else 1), COLUMNS, generator=generator)
    grad[:, 0::2] = 1.0
    return grad


def _with_params(leaf, parameters):
    """torch optimizers refuse an empty list, which a rank that owns nothing has."""
    leaf.optimizer.param_groups[0]['params'] = parameters
    return leaf


def _gather(tensor):
    """``tensor`` of every rank, stacked."""
    everyone = [torch.zeros_like(tensor) for _ in range(Utils.world_size)]
    torch.distributed.all_gather(everyone, tensor)
    return torch.stack(everyone)


def _build(pg_collection, config=CONFIG):
    """This rank's share of the model: the chained optimizer, its clipper, and which of the
    covered units it holds."""
    params = []
    for index, (expert, tp_sharded, gtp_sharded) in enumerate(TENSORS):
        gtp = pg_collection.expt_gtp_remat if expert else pg_collection.gtp_remat
        tp = pg_collection.tp
        grad, units = _full_grad(index, tp.size()), _units(index, tp.size())
        if tp_sharded and index == 0:
            shard = slice(tp.rank() * ROWS, (tp.rank() + 1) * ROWS)
            grad, units = grad[shard], units[shard]
        elif tp_sharded:
            columns = COLUMNS // tp.size()
            grad = grad[:, tp.rank() * columns : (tp.rank() + 1) * columns]
        if gtp_sharded:  # of the rows this TP rank has
            rows = ROWS // get_pg_size(gtp)
            shard = slice(get_pg_rank(gtp) * rows, (get_pg_rank(gtp) + 1) * rows)
            grad, units = grad[shard], units[shard]
        param = torch.nn.Parameter(torch.zeros_like(grad).cuda())
        param.grad = grad.clone().cuda()
        param.tensor_model_parallel = tp_sharded
        param.is_gtp_weight_remat = gtp_sharded
        param.allreduce = not expert
        param.units = units.cuda()
        if index == 0:  # as the optimizer factory marks a fused weight
            param.is_qkv, param.qkv_split_shapes = True, QKV_SHAPES
        params.append(param)
    # As the optimizer factory does: tag the param groups of the emerging optimizer.
    num_tensors = tag_tensors_for_grad_clip([{'params': params[:OTHER]}])

    # One data-parallel rank owns a matrix; its TP / GTP peers own the other shards.
    held, holds = [], torch.zeros(NUM_UNITS - 1)
    for index, (expert, *_) in enumerate(TENSORS[:OTHER]):
        owners = pg_collection.expt_dp if expert else pg_collection.dp_cp
        if owners.rank() == index % owners.size():
            held.append(params[index])
            holds[_units(index)] = 1.0
    stub = [torch.nn.Parameter(torch.zeros(1).cuda())]
    optimizer = ChainedOptimizer(
        [
            _with_params(_WholeOptimizer(stub, None, pg_collection.tp), held),
            _with_params(_WholeOptimizer(stub, None, pg_collection.tp), params[OTHER:]),
        ]
    )
    clipper = TensorGradClipper(optimizer, config, pg_collection, num_tensors)
    return optimizer, clipper, holds


@pytest.mark.launch_on_gb200
@pytest.mark.parametrize("tp_size", [2, 1])
def test_tensor_norms_are_the_full_tensors_norms(tp_size, monkeypatch):
    Utils.initialize_model_parallel(
        tensor_model_parallel_size=tp_size, gtp_remat_size=2, expert_gtp_remat_size=2
    )
    pg = ProcessGroupCollection.use_mpu_process_groups()
    _, clipper, holds = _build(pg)

    reduced = []
    all_reduce = torch.distributed.all_reduce

    def recording_all_reduce(tensor, *args, **kwargs):
        group = kwargs['group']
        reduced.append(group)
        all_reduce(tensor, *args, **kwargs)
        # Two groups that add the same numbers may round differently. Here they do, by enough
        # bits to survive the square root: a sum over a GTP group comes back higher on TP rank 1.
        if 'op' not in kwargs and (
            (group is pg.gtp_remat and pg.tp.rank() == 1)
            or (group is pg.expt_gtp_remat and pg.expt_tp.rank() == 1)
        ):
            tensor.mul_(1 + 2.0**-21)

    monkeypatch.setattr(torch.distributed, 'all_reduce', recording_all_reduce)
    norms = clipper.tensor_norms()
    monkeypatch.undo()
    norms, holds = _gather(norms).cpu(), _gather(holds.cuda()).cpu()

    # The norm of the whole tensor, or of all query, key or value rows of the fused weight, on
    # the ranks that hold a shard of it; zero elsewhere.
    expected = torch.stack(
        [
            _full_grad(index, tp_size)[_units(index, tp_size) == unit].norm()
            for index in range(OTHER)
            for unit in _units(index).unique()
        ]
    )
    torch.testing.assert_close(norms, expected * holds, rtol=1e-5, atol=0.0)
    # The same bits on every rank that holds a shard, although their sums differed: they then
    # compute one coefficient.
    assert torch.equal(norms, norms.amax(dim=0) * holds)
    # Only the groups that shard a tensor took part: nothing ran on a data-parallel group.
    shard_groups = (pg.tp, pg.gtp_remat, pg.expt_tp, pg.expt_gtp_remat)
    assert reduced and all(any(group is shard for shard in shard_groups) for group in reduced)


@pytest.mark.launch_on_gb200
@pytest.mark.parametrize("tp_size", [2, 1])
def test_a_spike_is_clipped_in_its_tensor_alone(tp_size):
    Utils.initialize_model_parallel(
        tensor_model_parallel_size=tp_size, gtp_remat_size=2, expert_gtp_remat_size=2
    )
    pg_collection = ProcessGroupCollection.use_mpu_process_groups()
    config = OptimizerConfig(clip_grad_tensor_warmup_steps=2)
    optimizer, clipper, _ = _build(pg_collection, config)
    optimizer.tensor_grad_clipper = clipper
    params = optimizer.get_parameters()
    healthy = [param.grad.clone() for param in params]

    beta, ratio = config.clip_grad_tensor_ema_beta, config.clip_grad_tensor_ratio

    def step(units=(), factor=128.0):
        for param, grad in zip(params, healthy):
            rows = torch.isin(param.units, torch.tensor(units, dtype=torch.long, device='cuda'))
            param.grad.copy_(grad * torch.where(rows, factor, 1.0)[:, None])
        return optimizer.step()

    # The two warm-up steps: the averages take the healthy norms. Unit 4 has no gradient in the
    # second, which its average skips: one update, and corrected for one.
    step()
    step((4,), 0.0)
    # A second spike in a tensor meets the average of (1, 1, ratio, 1) healthy norms, the older
    # the lighter: it took the norm the first spike was clipped to, not the spike.
    again = (beta**3 + beta**2 + ratio * beta + 1) / (beta**3 + beta**2 + beta + 1)
    # The second round is in a matrix that one data-parallel rank owns: wherever that group has
    # more than one rank, the others hold no clipped matrix and must leave theirs alone too.
    for spiked, average in ((SPIKED, 1.0), ((4,), 1.0), (SPIKED, again)):
        _, grad_norm, _ = step(spiked)
        # Per unit this rank holds: the smallest and the largest factor between what came back
        # and the healthy gradient, and the first element (healthy value 1.0).
        factors = torch.zeros(3, NUM_UNITS, device='cuda')
        for param, grad in zip(params, healthy):
            for unit in param.units.unique():
                rows = param.units == unit
                factor = param.grad[rows] / grad[rows]
                factors[:, unit] = torch.stack((factor.min(), factor.max(), param.grad[rows][0, 0]))
        factors = _gather(factors)
        global_clip = config.clip_grad / float(grad_norm)
        assert global_clip < 0.01  # the global norm is far above clip_grad
        for unit in range(NUM_UNITS):
            holders = factors[:, 2, unit] > 0
            low, high, first = factors[holders][:, :, unit].unbind(dim=1)
            if unit == NUM_UNITS - 1:
                # Outside the emerging optimizer: the global clip, as without the option.
                clipped = torch.full_like(low, (128.0 if unit in spiked else 1.0) * global_clip)
                torch.testing.assert_close(low, clipped, rtol=1e-5, atol=0.0)
                torch.testing.assert_close(high, clipped, rtol=1e-5, atol=0.0)
            elif unit in spiked:
                # Back at `ratio` times its average, by one coefficient on all holders.
                bound = torch.full_like(low, ratio * average)
                torch.testing.assert_close(low, bound, rtol=1e-5, atol=0.0)
                torch.testing.assert_close(high, bound, rtol=1e-5, atol=0.0)
                assert (first == first[0]).all()
            else:
                # Bitwise what went in: neither its own clip nor the global one touched it, and
                # the spiked key rows did not reach the query and value rows of their weight.
                assert (low == 1.0).all() and (high == 1.0).all(), unit

    # What is not finite stays in its tensor. NaN key rows: every other row comes back as it
    # went in. Unit 5, a matrix that every rank of its TP and GTP groups has whole, with a norm
    # whose square overflows: zero on all of them, not NaN.
    for param, grad in zip(params, healthy):
        param.grad.copy_(grad)
        param.grad[param.units == 1] = float('nan')
        param.grad[param.units == 5] *= 1.0e25
    clipper.clip()
    flags = torch.ones(2, device='cuda')  # the other rows are what went in; unit 5 is zero
    for param, grad in zip(params, healthy):
        whole = param.units == 5
        flags[0] *= (param.grad == grad)[~whole & (param.units != 1)].all()
        flags[1] *= (param.grad[whole] == 0).all()
    flags = _gather(flags).bool().all(dim=0)
    assert flags.all(), flags


@pytest.mark.parametrize("layout", ["pipeline", "uneven_holders", "no_owner"])
def test_unsupported_layouts_are_rejected(layout):
    """Tensors are numbered per pipeline stage; a norm sums over a shard group only if all of
    its ranks hold the tensor; and a tensor that no optimizer holds would never be clipped."""
    if layout == "pipeline":
        Utils.initialize_model_parallel(pipeline_model_parallel_size=2)
    else:  # two data-parallel ranks, the rest of the world GTP peers
        Utils.initialize_model_parallel(gtp_remat_size=Utils.world_size // 2)
    pg_collection = ProcessGroupCollection.use_mpu_process_groups()
    params = [] if layout == "pipeline" else [torch.nn.Parameter(torch.zeros(2, 2).cuda())]
    num_tensors = tag_tensors_for_grad_clip([{'params': params}])
    held = []
    if layout == "uneven_holders":
        # Every GTP rank has one data-parallel owner, but GTP peers do not share it.
        if pg_collection.gtp_remat.rank() % 2 == pg_collection.dp_cp.rank():
            held = params
    stub = [torch.nn.Parameter(torch.zeros(1).cuda())]
    leaf = _with_params(_WholeOptimizer(stub, None, pg_collection.tp), held)
    error = NotImplementedError if layout == "pipeline" else RuntimeError
    with pytest.raises(error, match="pipeline|holders"):
        TensorGradClipper(ChainedOptimizer([leaf]), CONFIG, pg_collection, num_tensors)


NUM_OWNED = 4  # tensors of the checkpoint test
TWO_WARMUP_STEPS = OptimizerConfig(clip_grad_tensor_warmup_steps=2, clip_grad_tensor_ema_beta=0.5)


def _step_grad(step, index):
    """Gradient of tensor ``index`` at ``step`` of the checkpoint test, the same on any rank."""
    generator = torch.Generator().manual_seed(1000 + 10 * step + index)
    return torch.randn(ROWS, COLUMNS, generator=generator).cuda()


def _owned_optimizer(pg_collection, granularity, shift, steps):
    """A chain of two leaves over NUM_OWNED covered tensors, tensor ``i`` owned by data-parallel
    rank ``i + shift`` (modulo the group size), and one more that the clip does not cover and
    every rank holds; after ``steps`` warm-up steps of per-tensor state. Returns it with the
    tensors this rank holds."""
    params = [torch.nn.Parameter(torch.zeros(ROWS, COLUMNS).cuda()) for _ in range(NUM_OWNED + 1)]
    num_tensors = tag_tensors_for_grad_clip([{'params': params[:NUM_OWNED]}])
    owners = pg_collection.dp_cp
    owned = [i for i in range(NUM_OWNED) if (i + shift) % owners.size() == owners.rank()]
    stub = [torch.nn.Parameter(torch.zeros(1).cuda())]
    optimizer = ChainedOptimizer(
        [
            _with_params(
                _WholeOptimizer(stub, None, pg_collection.tp),
                [params[i] for i in owned[half::2]] + params[NUM_OWNED:] * half,
            )
            for half in (0, 1)
        ]
    )
    if granularity == 'tensor':
        optimizer.tensor_grad_clipper = TensorGradClipper(
            optimizer, TWO_WARMUP_STEPS, pg_collection, num_tensors
        )
        for step in range(steps):
            for index in owned:
                params[index].grad = _step_grad(step, index)
            assert not optimizer.tensor_grad_clipper.clip()
    return optimizer, {index: params[index] for index in owned + [NUM_OWNED]}


@pytest.mark.launch_on_gb200
@pytest.mark.parametrize(
    "saved, mimo",
    [
        pytest.param('tensor', False, id='tensor'),
        pytest.param('tensor', True, id='tensor_mimo'),
        pytest.param('global', False, id='global_to_tensor'),
    ],
)
def test_clip_state_round_trips_through_a_checkpoint(saved, mimo, tmp_path_dist_ckpt):
    Utils.initialize_model_parallel()
    pg_collection = ProcessGroupCollection.use_mpu_process_groups()
    # What megatron/training/checkpointing.py records in the checkpoint's content metadata.
    metadata = {'tensor_grad_clip_state': True} if saved == 'tensor' else {}

    def wrap(optimizer):
        if not mimo:
            return optimizer
        info = ModuleOptimizerInfo(optimizer, None, pg_collection, is_active=True)
        return MimoOptimizer({'language': info}, CONFIG)

    source, _ = _owned_optimizer(pg_collection, saved, shift=0, steps=2)
    # The run that loads owns every covered tensor on another rank than the run that saved.
    target, held = _owned_optimizer(pg_collection, 'tensor', shift=1, steps=0)
    with TempNamedDir(tmp_path_dist_ckpt / f'tensor_grad_clip_{saved}_{mimo}') as ckpt_dir:
        save(wrap(source).sharded_state_dict({}, metadata=metadata), ckpt_dir)
        torch.distributed.barrier()
        template = wrap(target).sharded_state_dict({}, is_loading=True, metadata=metadata)
        wrap(target).load_state_dict(load(template, ckpt_dir))

    # The next step, with every gradient 128 times that of the last saved step.
    for index, param in held.items():
        param.grad = 128 * _step_grad(1, index)
    _, grad_norm, _ = wrap(target).step()
    norms = torch.zeros(NUM_OWNED + 1, device='cuda')
    for index, param in held.items():
        norms[index] = param.grad.norm()
    # Every rank checks every tensor.
    torch.distributed.all_reduce(norms, op=torch.distributed.ReduceOp.MAX)
    averages = []  # per covered tensor, its average after this step: it takes the clipped norm
    for index in range(NUM_OWNED + 1):
        if saved == 'tensor' and index < NUM_OWNED:
            # The two warm-up steps are over: the tensor is clipped to `ratio` times the average
            # of the two saved steps, which another rank held then.
            beta = TWO_WARMUP_STEPS.clip_grad_tensor_ema_beta
            before = [_step_grad(step, index).norm() for step in range(2)]
            bound = TWO_WARMUP_STEPS.clip_grad_tensor_ratio * (
                (beta * before[0] + before[1]) / (1 + beta)
            )
            averages.append((1 - beta) * (beta * (beta * before[0] + before[1]) + bound))
        else:
            # The global clip: for the tensor that is not covered, and for all of them when the
            # checkpoint had no state to ask for and the warm-up starts again.
            bound = 128 * _step_grad(1, index).norm() * CONFIG.clip_grad / float(grad_norm)
        torch.testing.assert_close(norms[index], bound, rtol=1e-5, atol=0.0)
    if averages:
        # The resumed run saves again. A step with small gradients takes every average below the
        # loaded one, which the ranks that do not hold a tensor still carry: the state to save
        # is the holders'.
        for index, param in held.items():
            param.grad = _step_grad(1, index) / 128
        wrap(target).step()
        small = [(1 - beta) * _step_grad(1, index).norm() / 128 for index in range(NUM_OWNED)]
        expected = torch.stack([beta * average + norm for average, norm in zip(averages, small)])
        (state,) = target.tensor_grad_clipper.sharded_state_dict().values()
        torch.testing.assert_close(state.data['ema'], expected.cpu(), rtol=1e-5, atol=0.0)


@pytest.mark.launch_on_gb200
@pytest.mark.parametrize("case", ["duplicated", "layer_sharded", "layer_sharded_moe"])
def test_end_to_end_run_is_the_global_run_until_the_warmup_ends(monkeypatch, case):
    """Through the training setup (Muon layer-wise, Adam in a DistributedOptimizer): as long as
    the warm-up lasts a per-tensor run is the globally clipped run, bitwise, and it leaves
    that run with the first step after the warm-up. The clip covers Muon's matrices and takes
    the norm of each. TP2 x DP with TensorParallelMuon; TP2 x GTP2 with LayerShardedMuon, once
    dense and once with expert-parallel experts."""
    if not HAVE_EMERGING_OPTIMIZERS:  # also with a package main's registry cannot import
        pytest.skip("emerging-optimizers package is required")
    from megatron.core.optimizer.emerging_optimizers import TensorParallelMuon
    from megatron.core.optimizer.layer_sharded_muon import LayerShardedMuon
    from megatron.core.tensor_parallel.generalized_tensor_parallelism import update_gtp_config
    from tests.unit_tests.optimizer.test_layer_sharded_e2e_parity import _COMMON, _MOE
    from tests.unit_tests.test_fp8_param import TestFP8Param

    layer_sharded = case != 'duplicated'
    if layer_sharded and Utils.world_size != 4:
        pytest.skip("Requires exactly 4 torchrun ranks for TP2 x GTP2")
    covered, counts, built, states = [], [], [], []

    def recording_tagger(param_groups):
        covered.extend(param for group in param_groups for param in group['params'])
        counts.append(tag_tensors_for_grad_clip(param_groups))
        return counts[-1]

    def muon_optimizers(optimizer):
        for child in getattr(optimizer, 'chained_optimizers', None) or ():
            yield from muon_optimizers(child)
        inner = vars(optimizer).get('optimizer')
        if isinstance(inner, TensorParallelMuon):
            yield inner

    class _Harness(TestFP8Param):
        def _on_model_built(self, model_chunks, optimizer, args):
            self.clipper = optimizer.tensor_grad_clipper
            for muon in muon_optimizers(optimizer):
                wired = list(getattr(muon, '_group_process_groups', {}).values())
                expert_gtp = getattr(muon.pg_collection, 'expt_gtp_remat', None)
                expert = expert_gtp is not None and any(gtp is expert_gtp for gtp, _ in wired)
                homes = getattr(muon, '_homes_set', False)
                built.append((type(muon), muon.tp_mode, homes and len(wired), expert))

    monkeypatch.setattr(optimizer_factory, 'tag_tensors_for_grad_clip', recording_tagger)
    steps = 6
    common = dict(
        fp8=None,
        num_steps=steps,
        num_layers=2,
        padded_vocab_size=512,
        hidden_size=256,
        num_attention_heads=8,
        ffn_hidden_size=512,
        global_batch_size=Utils.world_size // 2,
        optimizer="muon",
        muon_scalar_optimizer="adam",
        muon_num_ns_steps=5,
        muon_coefficient_type="quintic",
        lr=1e-3,
        clip_grad=0.01,  # far below the gradient norm: the global clip binds at every step
        hidden_dropout=0.0,
        attention_dropout=0.0,
        untie_embeddings_and_output_weights=True,
        overlap_param_gather=False,
        overlap_grad_reduce=False,
    )
    if layer_sharded:  # main's layer-sharded grid, with the same steps and clip
        common = dict(_COMMON, muon_tp_mode='layer_sharded', num_steps=steps, clip_grad=0.01)
        if case == 'layer_sharded_moe':  # EP2 x expert GTP2: the experts are expert-parallel
            common.update(
                _MOE,
                expert_model_parallel_size=2,
                expert_tensor_parallel_size=1,
                expert_tensor_parallel_num_weight_shards=2,
            )
    per_tensor = dict(clip_grad_granularity='tensor', clip_grad_tensor_warmup_steps=steps)
    harness = _Harness()
    harness.setup_method(None)
    harness.seq_length, harness.micro_batch_size = 64, 1
    try:
        losses = []
        for extra in ({}, per_tensor, {**per_tensor, 'clip_grad_tensor_warmup_steps': 2}):
            losses.append(
                harness._run_test_helper(
                    tp_size=2, recipe="tensorwise", fp8_param_gather=False, **common, **extra
                )
            )
            if harness.clipper is not None:
                states.append(harness.clipper.sharded_state_dict())
    finally:
        harness.teardown_method(None)
        if layer_sharded:
            update_gtp_config(pad_for_alignment=16, calculate_per_token_loss=False)
    global_run, warmup_only, two_warmup_steps = losses
    assert torch.isfinite(torch.stack(losses)).all() and global_run[-1] != global_run[0]
    assert torch.equal(global_run, warmup_only)
    # A loss is taken before its step: the first three follow two globally clipped steps at most.
    assert torch.equal(global_run[:3], two_warmup_steps[:3])
    assert not torch.equal(global_run[3:], two_warmup_steps[3:])
    # The factory built the optimizer of the case. A LayerShardedMuon without its homes set
    # steps like its parent, so its homes and its wired groups are part of the case.
    if layer_sharded:
        assert built and all(muon is LayerShardedMuon and wired for muon, _, wired, _ in built)
        # The experts' weights are exchanged over the expert GTP group when they are parallel.
        assert all(expert for *_, expert in built) == (case == 'layer_sharded_moe')
    else:
        assert built and {record[:2] for record in built} == {(TensorParallelMuon, 'duplicated')}
    # The optimizer factory gave the clip the matrices that Muon updates, and nothing else.
    assert covered and all(is_managed_by_layer_wise_optimizer(param) for param in covered)
    # Each run counted them with two more per layer: the fused attention weight is three tensors.
    fused = 2 * common['num_layers'] * len(counts)
    assert sum(map(sum, counts)) == len(covered) + fused
    # And the clip took a norm of every tensor it numbered, in each of its domains.
    assert len(states) == len(counts) == 2
    for state, count in zip(states, counts):
        assert set(state) == ({'dense', 'expert'} if case == 'layer_sharded_moe' else {'dense'})
        seen = torch.cat([part.data['count'] for part in state.values()])
        assert seen.numel() == sum(count) and bool((seen > 0).all())
