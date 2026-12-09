# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""End-to-end parity for layer-sharded Muon through the real training-loop path.

Runs ``setup_model_and_optimizer`` on a TP(2) x GTP_remat(2) grid and checks that the
loss trajectory of ``--muon-tp-mode layer_sharded`` (the two-stage exchange over a
genuine GTP_remat x TP domain) is bitwise identical to ``duplicated`` mode, and that under
``layer_sharded`` a single grouped ``[E, N, K]`` expert weight trains bitwise like the
discrete expert weights and keeps its optimizer state in the discrete layout's checkpoint
entries.

Skips at module level when GTP is unavailable (TransformerEngine < 2.19.0.dev0), like
``test_gtp_fp8_param_gather.py``.

Launch with 4 ranks:
  torchrun --nproc-per-node=4 -m pytest tests/unit_tests/optimizer/test_layer_sharded_e2e_parity.py
"""

import hashlib
import re
from itertools import chain

import pytest
import torch

pytest.importorskip("emerging_optimizers", reason="LayerShardedMuon requires emerging-optimizers")

from megatron.core.tensor_parallel.gtp_api import HAVE_GTP

if not HAVE_GTP:
    pytest.skip("GTP requires TransformerEngine >= 2.19", allow_module_level=True)

from megatron.core import parallel_state as mpu
from megatron.core.extensions import transformer_engine as te_ext
from megatron.core.optimizer.layer_sharded_muon import LayerShardedMuon
from megatron.training.checkpointing import save_checkpoint
from megatron.training.global_vars import get_args
from tests.unit_tests import test_fp8_param as fp8_param
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_fp8_param import TestFP8Param as _Harness
from tests.unit_tests.test_utilities import Utils, sync_checkpoint_config

# Plain bf16 run: the harness defaults to FP8, which is orthogonal here. ``fp8=None`` turns
# it off; the harness's positional ``recipe`` must then not be "mxfp8", because validate_args
# ties GTP + mxfp8 to --fp8-param-gather.
_RECIPE = "tensorwise"
_COMMON = dict(
    fp8=None,
    num_steps=8,
    num_layers=2,
    padded_vocab_size=512,
    hidden_size=256,
    num_attention_heads=8,
    ffn_hidden_size=512,
    global_batch_size=2,
    optimizer="muon",
    muon_scalar_optimizer="adam",
    muon_momentum=0.9,
    muon_scale_mode="spectral",
    muon_num_ns_steps=5,
    muon_coefficient_type="quintic",
    muon_split_qkv=False,
    lr=1e-3,
    clip_grad=0.0,
    hidden_dropout=0.0,
    attention_dropout=0.0,
    # 4 shards per weight over TP 2 => GTP_remat 2: a genuinely 2-D (GTP_remat x TP) domain.
    tensor_parallel_num_weight_shards=4,
    untie_embeddings_and_output_weights=True,
    overlap_param_gather=False,
    overlap_grad_reduce=False,
)

_MOE = dict(
    num_experts=2,
    moe_grouped_gemm=True,
    moe_single_grouped_weight=False,
    moe_ffn_hidden_size=512,
    expert_model_parallel_size=1,
    expert_tensor_parallel_size=2,
    expert_tensor_parallel_num_weight_shards=4,
    moe_token_dispatcher_type="alltoall",
    moe_router_topk=1,
    moe_router_pre_softmax=True,
    moe_router_load_balancing_type="none",
    moe_aux_loss_coeff=0.0,
    add_bias_linear=False,
)


class _LayerShardedHarness(_Harness):
    """Records, right after construction, which optimizer instances and exchange paths exist."""

    def _on_model_built(self, model_chunks, optimizer, args):
        found = []

        def visit(opt):
            if isinstance(opt, LayerShardedMuon):
                found.append(opt)
                return
            children = getattr(opt, 'chained_optimizers', None)
            if children:
                # ChainedOptimizer (incl. LayerWiseDistributedOptimizer): its ``optimizer``
                # property asserts a single child, so recurse into the children instead.
                for child in children:
                    visit(child)
                return
            # Float16OptimizerWithFloat16Params / FP32Optimizer store the base optimizer as
            # a plain attribute; vars() avoids triggering any property.
            inner = vars(opt).get('optimizer')
            if inner is not None and inner is not opt:
                visit(inner)

        visit(optimizer)
        wired = [pgs for o in found for pgs in o._group_process_groups.values()]
        # Single grouped expert weights ([E, N, K]) this rank's LayerShardedMuon steps.
        self.stacked_params = sum(
            p.dim() == 3 for o in found for group in o.param_groups for p in group['params']
        )
        self.layer_sharded_instances = len(found)
        self.wired_groups = len(wired)
        # A domain is 2-D only when both axis groups are non-trivial.
        self.two_d_groups = sum(
            1
            for pgs in wired
            if pgs[0] is not None and pgs[0].size() > 1 and pgs[1] is not None and pgs[1].size() > 1
        )


def _assert_bitwise_across_ranks(loss_ref, loss_test, label, names=("duplicated", "layer_sharded")):
    local = torch.stack((loss_ref, loss_test)).cuda()
    gathered = [torch.empty_like(local) for _ in range(torch.distributed.get_world_size())]
    torch.distributed.all_gather(gathered, local)
    for rank, pair in enumerate(gathered):
        finite = bool(torch.isfinite(pair).all())
        assert finite, f"{label}: non-finite loss on rank {rank}: {pair.tolist()}"
        max_diff = (pair[0] - pair[1]).abs().max().item()
        assert torch.equal(pair[0], pair[1]), (
            f"{label}: rank {rank} diverges, max |diff|={max_diff:.3e}\n"
            f"  {names[0]}: {pair[0].tolist()}\n  {names[1]}: {pair[1].tolist()}"
        )


def _run_pair(extra, label):
    if Utils.world_size != 4:
        pytest.skip("Requires exactly 4 torchrun ranks for TP2 x GTP2")
    harness = _LayerShardedHarness()
    harness.setup_method(None)
    harness.seq_length = 64
    harness.micro_batch_size = 1
    try:
        common = {**_COMMON, **extra}
        loss_dup = harness._run_test_helper(
            tp_size=2, recipe=_RECIPE, fp8_param_gather=False, muon_tp_mode="duplicated", **common
        )
        assert harness.layer_sharded_instances == 0
        loss_lsh = harness._run_test_helper(
            tp_size=2,
            recipe=_RECIPE,
            fp8_param_gather=False,
            muon_tp_mode="layer_sharded",
            **common,
        )
        assert harness.layer_sharded_instances >= 1, "no LayerShardedMuon was constructed"
        assert harness.wired_groups > 0, "the layer-wise wiring assigned no NS homes"
        assert harness.two_d_groups == harness.wired_groups, (
            f"only {harness.two_d_groups} of {harness.wired_groups} wired groups span a 2-D "
            "(GTP_remat x TP) domain; the test grid is not what it claims"
        )
        _assert_bitwise_across_ranks(loss_dup, loss_lsh, label)
        if torch.distributed.get_rank() == 0:
            print(
                f"[{label}] {len(loss_dup)} steps bitwise identical; LayerShardedMuon "
                f"instances={harness.layer_sharded_instances}, two-stage groups="
                f"{harness.wired_groups}, losses={loss_lsh.tolist()}"
            )
    finally:
        harness.teardown_method(None)
        from megatron.core.tensor_parallel.generalized_tensor_parallelism import update_gtp_config

        update_gtp_config(pad_for_alignment=16, calculate_per_token_loss=False)


@pytest.mark.launch_on_gb200
def test_dense_layer_sharded_matches_duplicated_end_to_end():
    """Dense GPT, TP2 x GTP2: layer_sharded (two-stage) through the training loop ==
    duplicated, bitwise."""
    _run_pair({}, "dense")


@pytest.mark.launch_on_gb200
def test_moe_layer_sharded_matches_duplicated_end_to_end():
    """GPT-MoE (EP1, ETP2 x EGTP2): layer_sharded (two-stage) == duplicated, bitwise."""
    _run_pair(_MOE, "moe")


def _world_sum(value):
    total = torch.tensor([value], device="cuda")
    torch.distributed.all_reduce(total)
    return int(total.item())


# Expert TP 1 runs Newton-Schulz on the rank that owns the matrix, and the two layouts elect
# different owners (a whole stack against one matrix). The harness reduces gradients over
# expert DP only under overlap_grad_reduce, so that case turns it on; EP 2 keeps expert DP at
# 2, where the reduced gradient does not depend on the owner.
_SINGLE_WEIGHT_CASES = {
    "etp2": dict(expert_tensor_parallel_size=2),
    "etp1_ep2": dict(
        expert_tensor_parallel_size=1,
        expert_model_parallel_size=2,
        num_experts=4,
        overlap_grad_reduce=True,
    ),
}


def _single_weight_args(case):
    """Harness arguments of a single-weight case under layer_sharded. No expert GTP: GTP does
    not shard a single grouped weight."""
    overrides = _SINGLE_WEIGHT_CASES[case]
    return {
        **_COMMON,
        **_MOE,
        "moe_use_grouped_tensor": True,
        **overrides,
        "expert_tensor_parallel_num_weight_shards": overrides["expert_tensor_parallel_size"],
        "muon_tp_mode": "layer_sharded",
    }


@pytest.mark.launch_on_gb200
@pytest.mark.parametrize("case", list(_SINGLE_WEIGHT_CASES))
def test_moe_single_grouped_weight_matches_discrete_end_to_end(case):
    """GPT-MoE under layer_sharded, expert DP 2: a single grouped [E, N, K] expert weight
    trains bitwise like the discrete weights, through the TP exchange (ETP2) and through
    local Newton-Schulz (ETP1 with EP2)."""
    if Utils.world_size != 4:
        pytest.skip("Requires exactly 4 torchrun ranks")
    if not te_ext._TE_GROUPED_LINEAR_SUPPORTS_GROUPED_TENSOR:
        pytest.skip("Requires a TransformerEngine GroupedLinear with use_grouped_tensor")
    common = _single_weight_args(case)
    harness = _LayerShardedHarness()
    harness.setup_method(None)
    harness.seq_length = 64
    harness.micro_batch_size = 1
    try:
        losses, stacked = [], []
        for single in (False, True):
            losses.append(
                harness._run_test_helper(
                    tp_size=2,
                    recipe=_RECIPE,
                    fp8_param_gather=False,
                    **{**common, "moe_single_grouped_weight": single},
                )
            )
            stacked.append(_world_sum(harness.stacked_params))
        assert stacked[0] == 0, "the discrete run holds a 3-D Muon param"
        assert stacked[1] > 0, "no single grouped weight reached LayerShardedMuon"
        _assert_bitwise_across_ranks(*losses, f"single-{case}", names=("discrete", "single"))
    finally:
        harness.teardown_method(None)
        from megatron.core.tensor_parallel.generalized_tensor_parallelism import update_gtp_config

        update_gtp_config(pad_for_alignment=16, calculate_per_token_loss=False)


_EXPERT_WEIGHT = re.compile(r"(.*\.experts\.linear_fc[12]\.weight)(\d*)$")
_STEPS_BEFORE_SAVE = 2


def _expert_muon_state(model_chunks, optimizer, args):
    """``{(expert weight, global expert, state): sha256}`` over all ranks, for the FP32 master
    and the momentum of every expert matrix a LayerShardedMuon steps, whether the matrix is a
    parameter of its own (``weight3``) or member 3 of a single grouped ``weight``."""
    names = {id(param): name for name, param in model_chunks[0].named_parameters()}
    local_experts = args.num_experts // args.expert_model_parallel_size
    first_expert = mpu.get_expert_model_parallel_rank() * local_experts
    state = {}

    def visit(opt):
        for child in getattr(opt, "chained_optimizers", None) or ():
            visit(child)
        inner = vars(opt).get("optimizer")
        if not isinstance(inner, LayerShardedMuon):
            return
        for model_param, main_param in zip(
            chain.from_iterable(opt.float16_groups),
            chain.from_iterable(opt.fp32_from_float16_groups),
            strict=True,
        ):
            match = _EXPERT_WEIGHT.match(names.get(id(model_param), ""))
            if match is None:
                continue
            momentum = inner.state[main_param]["momentum_buffer"]
            if main_param.dim() == 3:
                members = enumerate(zip(main_param, momentum, strict=True))
            else:
                members = [(int(match[2]), (main_param, momentum))]
            for expert, tensors in members:
                for kind, tensor in zip(("fp32_param", "momentum_buffer"), tensors, strict=True):
                    digest = hashlib.sha256(tensor.detach().cpu().numpy().tobytes()).hexdigest()
                    state[(match[1], first_expert + expert, kind)] = digest

    visit(optimizer)
    per_rank = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(per_rank, state)
    merged = {}
    for rank_state in per_rank:
        assert merged.keys().isdisjoint(rank_state), "an expert matrix is stepped on two ranks"
        merged.update(rank_state)
    return merged


@pytest.mark.launch_on_gb200
@pytest.mark.parametrize(
    "saved_single", [False, True], ids=["discrete_to_single", "single_to_discrete"]
)
def test_moe_single_grouped_weight_optimizer_state_resumes_in_either_layout(
    tmp_path_dist_ckpt, monkeypatch, saved_single
):
    """The momentum and the FP32 master of a single grouped [E, N, K] expert weight are saved
    in the checkpoint entries of the discrete layout: a checkpoint saved by one layout gives
    the other layout, built from other initial weights, the state of every expert matrix."""
    if Utils.world_size != 4:
        pytest.skip("Requires exactly 4 torchrun ranks")
    if not te_ext._TE_GROUPED_LINEAR_SUPPORTS_GROUPED_TENSOR:
        pytest.skip("Requires a TransformerEngine GroupedLinear with use_grouped_tensor")
    # The harness keeps neither the optimizer nor the scheduler that save_checkpoint needs.
    built = []
    setup_model_and_optimizer = fp8_param.setup_model_and_optimizer

    def setup_and_keep(*args, **kwargs):
        built[:] = setup_model_and_optimizer(*args, **kwargs)
        return tuple(built)

    monkeypatch.setattr(fp8_param, "setup_model_and_optimizer", setup_and_keep)

    # TempNamedDir(sync=True) barriers, so the process group has to exist first.
    Utils.initialize_distributed()
    harness = _LayerShardedHarness()
    harness.setup_method(None)
    harness.seq_length = 64
    harness.micro_batch_size = 1
    try:
        with TempNamedDir(tmp_path_dist_ckpt / "lsm_single_weight_resume", sync=True) as ckpt_dir:
            common = {
                **_single_weight_args("etp1_ep2"),
                "save": str(ckpt_dir),
                "load": str(ckpt_dir),
                "save_interval": 1,
                "ckpt_format": "torch_dist",
                "async_save": False,
                "save_tokenizer_assets": False,
            }

            def build(single, num_steps):
                harness._run_test_helper(
                    tp_size=2,
                    recipe=_RECIPE,
                    fp8_param_gather=False,
                    **{**common, "num_steps": num_steps, "moe_single_grouped_weight": single},
                )
                return built

            model, optimizer, opt_param_scheduler = build(saved_single, _STEPS_BEFORE_SAVE)
            expert_matrices = 2 * get_args().num_layers * get_args().num_experts
            saved = _expert_muon_state(model, optimizer, get_args())
            sync_checkpoint_config(get_args())
            save_checkpoint(_STEPS_BEFORE_SAVE, model, optimizer, opt_param_scheduler, 0)
            torch.distributed.barrier()
            del model, optimizer, opt_param_scheduler

            # Other initial weights: only the checkpoint can make the two runs agree. Setup
            # resumes from the directory by itself, as training does with --load.
            monkeypatch.setattr(fp8_param, "_SEED", fp8_param._SEED + 1)
            model, optimizer, _ = build(not saved_single, 0)
            loaded = _expert_muon_state(model, optimizer, get_args())

        # A master and a momentum per expert matrix (fc1 and fc2 of every layer and expert).
        assert len(saved) == 2 * expert_matrices, sorted(saved)
        differing = sorted(
            key for key in saved.keys() | loaded.keys() if saved.get(key) != loaded.get(key)
        )
        assert not differing, (
            f"{len(differing)} of {len(saved)} expert states differ after the load "
            f"(saved single={saved_single}): {differing[:4]}"
        )
    finally:
        del built[:]
        harness.teardown_method(None)
        from megatron.core.tensor_parallel.generalized_tensor_parallelism import update_gtp_config

        update_gtp_config(pad_for_alignment=16, calculate_per_token_loss=False)
