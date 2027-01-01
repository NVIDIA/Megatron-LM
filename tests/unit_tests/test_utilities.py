# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
import gc
import os
import sys
from argparse import Namespace
from contextlib import contextmanager
from datetime import timedelta
from types import SimpleNamespace
from typing import Literal

import torch
from torch._C._distributed_c10d import PrefixStore
from torch.distributed import rendezvous

import megatron.core.parallel_state as ps
from megatron.core.inference import utils as inference_utils
from megatron.core.inference.utils import DeferredFullGC, InferenceMode
from megatron.core.tensor_parallel import random as tp_random
from megatron.core.transformer import cuda_graphs, multi_token_prediction
from megatron.core.transformer.module import MegatronModule
from megatron.core.utils import is_te_min_version
from megatron.training.argument_utils import (
    gpt_config_from_args,
    hybrid_config_from_args,
    pretrain_cfg_container_from_args,
)

try:
    from transformer_engine.pytorch import distributed as te_distributed
except ImportError:
    te_distributed = None

try:
    from transformer_engine.pytorch.quantization import FP8GlobalStateManager
except ImportError:
    try:
        from transformer_engine.pytorch.fp8 import FP8GlobalStateManager
    except ImportError:
        FP8GlobalStateManager = None

_NVTE_ATTN_ENV_VARS = (
    'NVTE_FLASH_ATTN',
    'NVTE_FUSED_ATTN',
    'NVTE_UNFUSED_ATTN',
    'NVTE_FLASH_ATTN_V2',
    'NVTE_FLASH_ATTN_V3',
    'NVTE_FLASH_ATTN_V4',
)


def make_flops_test_layer(module_type, config, **children):
    """Build a layer for FLOP accounting without allocating parameters or process groups."""
    module = module_type.__new__(module_type)
    MegatronModule.__init__(module, config)
    for name, child in children.items():
        setattr(module, name, child)
    return module


def make_hybrid_flops_test_chunk(
    config, layers, *, post_process=True, pp_group=None, vocab_size=32
):
    """Build a pipeline chunk from the layer instances whose work the test exercises."""
    from megatron.core.models.hybrid.hybrid_block import HybridStack
    from megatron.core.models.hybrid.hybrid_model import HybridModel

    return make_flops_test_layer(
        HybridModel,
        config,
        decoder=make_flops_test_layer(HybridStack, config, layers=torch.nn.ModuleList(layers)),
        mtp_process=False,
        post_process=post_process,
        vocab_size=vocab_size,
        share_embeddings_and_output_weights=False,
        output_layer=(
            torch.nn.Linear(config.hidden_size, vocab_size, bias=False, device="meta")
            if post_process
            else None
        ),
        pg_collection=SimpleNamespace(pp=pp_group),
    )


class TestModel(torch.nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        num_layers: int,
        bias: bool,
        shared_embedding: bool = False,
    ):
        super().__init__()
        self.layers = torch.nn.ModuleList(
            [torch.nn.Linear(input_dim, output_dim, bias) for _ in range(num_layers)]
        )
        if shared_embedding:
            self.layers[-1].weight.shared_embedding = True


def clear_nvte_env_vars():
    """Clear NVTE attention backend environment variables."""
    for name in _NVTE_ATTN_ENV_VARS:
        os.environ.pop(name, None)


def reset_cuda_graph_global_state():
    """Reset the process-global CUDA-graph state a passing test can leave behind."""
    record = cuda_graphs._CudagraphGlobalRecord
    # TestLLaVACudaGraph is an example of where the pool leaks.
    # TestPackedSeqCudagraphs is an example that is affected by a leaked pool.

    # TestMHCWithCudaGraph is an example of where training records leak.
    # TestLocalCudagraphPipelineOutput is an example that is affected by leaked training records.
    if (
        record.cudagraph_record
        or record.cudagraph_inference_record
        or record.cudagraph_created
        or record._saved_tensors_observer is not None
        or cuda_graphs.CudaGraphManager.global_mempool is not None
    ):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        cuda_graphs.delete_cuda_graphs()
    # The first CudaGraphManager switches to the capture stream; clear it so the next test's
    # first manager does so again (the previous capture returned to the default stream).
    cuda_graphs.CudaGraphManager.global_capture_stream = None


def _snapshot_torch_settings():
    return {
        "deterministic": (
            torch.are_deterministic_algorithms_enabled(),
            torch.is_deterministic_algorithms_warn_only_enabled(),
        ),
        "fill_uninitialized_memory": torch.utils.deterministic.fill_uninitialized_memory,
        "cudnn": (
            torch.backends.cudnn.deterministic,
            torch.backends.cudnn.benchmark,
            torch.backends.cudnn.allow_tf32,
        ),
        "matmul": (
            torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        ),
    }


def _restore_torch_settings(settings):
    mode, warn_only = settings["deterministic"]
    torch.use_deterministic_algorithms(mode, warn_only=warn_only)
    torch.utils.deterministic.fill_uninitialized_memory = settings["fill_uninitialized_memory"]
    # Restore the snapshot within PyTorch's scoped mutation context, retaining its freeze state.
    with torch.backends.__allow_nonbracketed_mutation():
        (
            torch.backends.cudnn.deterministic,
            torch.backends.cudnn.benchmark,
            torch.backends.cudnn.allow_tf32,
        ) = settings["cudnn"]
    (
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
    ) = settings["matmul"]


def test_restore_torch_settings_with_frozen_backend_flags():
    original = _snapshot_torch_settings()
    with torch.backends.__allow_nonbracketed_mutation():
        try:
            torch.backends.cudnn.deterministic = not original["cudnn"][0]
            torch.backends.cudnn.benchmark = not original["cudnn"][1]
            torch.backends.cudnn.allow_tf32 = not original["cudnn"][2]
            torch.backends.disable_global_flags()
            _restore_torch_settings(original)
            assert _snapshot_torch_settings() == original
            assert torch.backends.flags_frozen()
        finally:
            _restore_torch_settings(original)


def snapshot_process_state():
    """Capture process-global settings a test may change; restoring puts back the values."""
    state = {
        # Set by every engine, cleared only by suspend(); breaks TestInferenceTopKRouter.
        "inference_mode": (InferenceMode._is_active, InferenceMode._use_bounded_mxfp8_rows),
        # Engines stop automatic full collections in the defer_full gc mode; only suspend() or
        # shutdown() undoes it, so a test that stops short leaves them off for every later test.
        "gc": DeferredFullGC.is_active(),
        # The first init fixes the tracker type;
        # TestPartialCudaGraph forces TE, TestMTPCudaGraphInference the no-op one.
        "rng_tracker": (
            tp_random._CUDA_RNG_STATE_TRACKER,
            tp_random._CUDA_RNG_STATE_TRACKER_INITIALIZED,
        ),
        # test_thd_format (deterministic), TestGPTModelBatchInvariant (tf32),
        # test_guard_agrees_with_config_resolution (fill_uninitialized_memory).
        "torch": _snapshot_torch_settings(),
    }
    if te_distributed is not None:
        # TestParallelAttention fills it with byte tensors;
        # test_forward_backward_func_with_full_cuda_graph then expects generators.
        state["te_rng_states"] = te_distributed._ALL_ACTIVE_RNG_STATES
    return state


def restore_process_state(state):
    """Return every item captured by `snapshot_process_state` to its captured value."""
    InferenceMode._is_active, InferenceMode._use_bounded_mxfp8_rows = state["inference_mode"]
    if DeferredFullGC.is_active() and not state["gc"]:
        # The garbage whose collection was deferred is only reclaimed by a full collection,
        # which this runs rather than leave it for CPython's next one.
        DeferredFullGC.unset_active()
    tp_random._CUDA_RNG_STATE_TRACKER, tp_random._CUDA_RNG_STATE_TRACKER_INITIALIZED = state[
        "rng_tracker"
    ]
    _restore_torch_settings(state["torch"])
    if "te_rng_states" in state:
        te_distributed._ALL_ACTIVE_RNG_STATES = state["te_rng_states"]


@contextmanager
def frozen_heap():
    """Leave every object that exists now out of the garbage collector's scans until exit.

    A test package's first test finds the heap holding what the process imported (megatron, TE,
    FLA, transformers), which lives as long as the process. A full gc.collect() walks all of it,
    about 0.45 s per call in an inference test process, and engine tests collect several times
    per test. Frozen, those objects stay alive and reachable; collections just skip them. Before
    PyTorch 2.9, a CUDA graph capture that freezes the heap itself thaws this freeze when it ends.
    """
    gc.freeze()
    try:
        yield
    finally:
        gc.unfreeze()


def _registered_process_groups():
    """The process groups torch still holds.

    A test may destroy groups itself, by walking this map or by destroying the default group,
    which destroys them all; those groups are no longer here and can't be destroyed again.
    """
    return torch.distributed.distributed_c10d._world.pg_map


def _release_cuda_graphs():
    """CUDA graphs, whose captured collectives run on the groups: the layer and inference graphs
    (reset_cuda_graph_global_state) and the full-iteration graphs FullCudaGraphWrapper keeps on
    its class, which the layer graphs' teardown does not reach."""
    reset_cuda_graph_global_state()
    full_cuda_graph = sys.modules.get("megatron.core.full_cuda_graph")
    if full_cuda_graph is not None:
        wrapper = full_cuda_graph.FullCudaGraphWrapper
        if any(graph is not None for graph in wrapper.cuda_graph.values()):
            # reset_cuda_graph reads and writes only class state.
            wrapper.reset_cuda_graph(None)


def _release_moe_all_to_all_buffers():
    """The MoE all-to-all buffers bound to an expert-parallel group (fused_a2a). DeepEP's two
    buffers are rebuilt when the group changes, which would free the old one after its group is
    destroyed; HybridEP's is reused whatever group it was built on."""
    fused_a2a = sys.modules.get("megatron.core.transformer.moe.fused_a2a")
    if fused_a2a is not None:
        fused_a2a._buffer = None
        fused_a2a._elastic_buffer = None
        fused_a2a.reset_hybrid_ep_buffer()


def _release_generalized_tensor_parallel_state():
    """GTP's process-wide weight-gradient state (reset_gtp_state): the parameters whose
    accumulated weight gradients wait for a reduce-scatter on their group, and the prefetch-chain
    and wgrad-ring state. A later test's gradient fence would otherwise flush an earlier test's
    pending parameters on that test's group."""
    gtp = sys.modules.get("megatron.core.tensor_parallel.generalized_tensor_parallelism")
    if gtp is not None:
        gtp.reset_gtp_state()


def _release_gtp_symmetric_memory_pools():
    """The GTP symmetric-memory pools, registered on their groups by group name."""
    gtp_symmetric_memory = sys.modules.get("megatron.core.tensor_parallel.gtp_symmetric_memory")
    if gtp_symmetric_memory is not None:
        gtp_symmetric_memory.deregister_and_clear_gtp_symm_pools()


# Process-wide state built on model-parallel NCCL groups that would outlive the test that made
# it. Utils.release_model_parallel runs each entry while the groups are still alive, before they
# are destroyed when the test ends; CUDA graphs go first, since their captures can use the
# others. parallel_state's own teardown already releases the NCCL EP context, MoonEP's windows
# and the symmetric-memory manager. New state of this kind registers here.
PROCESS_GROUP_STATE_RELEASERS = [
    _release_cuda_graphs,
    _release_moe_all_to_all_buffers,
    # The pools are deregistered while the GTP state's wgrad rings, allocated from them, are alive.
    _release_gtp_symmetric_memory_pools,
    _release_generalized_tensor_parallel_state,
]


def reset_transient_process_state():
    """Drop the lazily built caches no later test may inherit."""
    reset_cuda_graph_global_state()
    # Sized at the first num_layers seen; TestMTPLossLoggingHelper reads it back.
    multi_token_prediction.MTPLossLoggingHelper.tracker.clear()
    # Built from the first model (TestMTPCudaGraphExpertParallel resets it by hand).
    inference_utils.moe_layer_cache = None
    inference_utils._moe_metadata_sync_initialized = False


def te_reads_legacy_grouped_env() -> bool:
    """TE before 2.21 selects single grouped parameters and CuTeDSL fusion through env vars."""
    return not is_te_min_version("2.21.0")


def is_nccl_ep_available():
    """NCCL EP built into TE, with the ``ep_bootstrap`` signature mcore actually calls.

    A bare import probe of ``transformer_engine.pytorch.ep`` is not enough: TE releases ship the
    module with an older API (v2.17/v2.18 predate the ``num_topk`` / ``drop_on_overflow`` kwargs
    and require ``recv_capacity_per_rank``), so the import succeeds but
    ``ensure_nccl_ep_bootstrapped`` raises TypeError on the first bootstrap of every ncclEP path.
    Probe the signature instead: ``num_topk`` and ``drop_on_overflow`` must be accepted (mcore
    always passes them) and ``recv_capacity_per_rank`` must be optional (``None`` selects eager
    mode, which the over-budget replay depends on).
    """
    from megatron.core.transformer.moe.fused_a2a import HAVE_TE_EP

    if not HAVE_TE_EP:
        return False

    import inspect

    from transformer_engine.pytorch.ep import ep_bootstrap

    params = inspect.signature(ep_bootstrap).parameters
    recv_capacity = params.get("recv_capacity_per_rank")
    return (
        recv_capacity is not None
        and recv_capacity.default is None
        and "num_topk" in params
        and "drop_on_overflow" in params
    )


def is_nccl_ep_zero_copy_available():
    """Zero-copy needs the TE symm-mem APIs (symm_mem_alloc/is_symm_backed) on top of NCCL EP."""
    if not is_nccl_ep_available():
        return False
    try:
        from transformer_engine.pytorch.ep import is_symm_backed, symm_mem_alloc  # noqa: F401
    except ImportError:
        return False
    return True


def is_op_fuser_available():
    """The static-shape/zero-copy path runs the TE op-fuser grouped GEMM (needs TE>=2.14 ops)."""
    from megatron.core.utils import is_te_min_version

    try:
        from transformer_engine.pytorch.ops import GroupedLinear, ScaledSwiGLU  # noqa: F401
    except ImportError:
        return False
    return is_te_min_version("2.14.0")


def is_nccl_ep_fp8_dispatch_available():
    """MXFP8 wire dtypes need a TE build whose EpBuffer takes the quant recipes AND that returns
    the plain-tensor MXFP8 carrier (mxfp8_carrier_to_grouped, TE PR #3355 -- older quant-recipe
    builds return a GroupedTensor payload the op-fuser attrs cannot rebuild), plus MXFP8 hardware
    support (Blackwell) for the quantize kernels and the grouped GEMM."""
    if not is_nccl_ep_available():
        return False
    import inspect

    try:
        import transformer_engine.pytorch.ep as te_ep
        from transformer_engine.pytorch.fp8 import check_mxfp8_support
    except ImportError:
        return False
    if "dispatch_fwd_quant_recipe" not in inspect.signature(te_ep.EpBuffer).parameters:
        return False
    if not hasattr(te_ep, "mxfp8_carrier_to_grouped"):
        return False
    return check_mxfp8_support()[0]


class Utils:

    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    # Global rank, which LOCAL_RANK only matches when the launch is confined to one
    # node. Reading LOCAL_RANK here makes every node claim ranks 0..local_size-1 of
    # the rendezvous, so multi-node runs hang on duplicate check-ins.
    rank = int(os.environ.get('RANK', os.environ.get('LOCAL_RANK', '0')))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    inited = False
    store = None
    # Model-parallel process groups dropped by destroy_model_parallel(). The
    # destroy_retired_process_groups fixture in conftest.py destroys them once the
    # test finishes.
    retired_process_groups = []
    # Default for initialize_model_parallel's create_gloo_process_groups. A package whose
    # tests never use Gloo groups can turn it off in its conftest.py: each group costs a
    # TCP rendezvous to create and a blocking teardown to destroy.
    create_gloo_process_groups = True
    # Whether the NCCL groups model-parallel init created are destroyed once their test ends.
    # parallel_state drops its references, but torch keeps every group, and the threads it
    # starts, until destroy_process_group(). A test process that initializes model parallelism
    # in thousands of tests would hold thousands of groups and run out of threads ("Process
    # group watchdog thread terminated with exception: Resource temporarily unavailable").
    # destroy_model_parallel and a re-initialization release the groups, and they are destroyed
    # when the test ends: a test may still use objects built on them after a re-initialization,
    # such as a checkpoint's device mesh. The root conftest.py turns this on for each test under
    # DESTROY_NCCL_GROUPS_PATHS, unless its class sets keep_nccl_process_groups.
    destroy_nccl_process_groups = False
    # NCCL groups released during the current test, destroyed when it ends.
    released_nccl_groups = []

    @staticmethod
    def initialize_distributed():
        clear_nvte_env_vars()
        if torch.cuda.is_available():
            # Also when another test already created the default group without binding one.
            torch.cuda.set_device(Utils.local_rank % torch.cuda.device_count())

        if not torch.distributed.is_initialized() and Utils.rank >= 0:
            print(
                f'Initializing torch.distributed with rank: {Utils.rank}, '
                f'world_size: {Utils.world_size}'
            )
            init_method = 'tcp://'
            master_ip = os.getenv('MASTER_ADDR', 'localhost')
            master_port = os.getenv('MASTER_PORT', '29500')
            init_method += master_ip + ':' + master_port
            rendezvous_iterator = rendezvous(
                init_method, Utils.rank, Utils.world_size, timeout=timedelta(minutes=1)
            )
            store, rank, world_size = next(rendezvous_iterator)
            store.set_timeout(timedelta(minutes=1))

            # Use a PrefixStore to avoid accidental overrides of keys used by
            # different systems (e.g. RPC) in case the store is multi-tenant.
            store = PrefixStore("default_pg", store)
            Utils.store = store

            torch.distributed.init_process_group(
                backend='nccl', world_size=Utils.world_size, rank=Utils.rank, store=store
            )

            torch.distributed.barrier()
        Utils.inited = True

    @staticmethod
    @contextmanager
    def interleaved_group(size):
        """Yield this rank's TP group, interleaving its members across WORLD."""
        if size <= 0 or Utils.world_size % size:
            raise ValueError(f"group size {size} must be a positive divisor of {Utils.world_size}")
        Utils.initialize_distributed()
        stride = Utils.world_size // size
        group = None
        for offset in range(stride):
            ranks = list(range(offset, Utils.world_size, stride))
            candidate = torch.distributed.new_group(ranks)
            if Utils.rank in ranks:
                group = candidate
        assert group is not None, "rank must belong to an interleaved group"
        try:
            yield group
        finally:
            torch.distributed.barrier()
            torch.distributed.destroy_process_group(group)

    @staticmethod
    def set_world_size(world_size=None, rank=None):
        Utils.world_size = torch.cuda.device_count() if world_size is None else world_size
        if (
            torch.distributed.is_initialized()
            and Utils.world_size != torch.distributed.get_world_size()
        ):
            torch.distributed.destroy_process_group()

        if rank is None:
            Utils.rank = int(os.environ.get('RANK', os.environ.get('LOCAL_RANK', '0')))
            if Utils.rank >= Utils.world_size:
                Utils.rank = -1
        else:
            Utils.rank = rank

    @staticmethod
    def destroy_model_parallel():
        clear_nvte_env_vars()
        if not Utils.inited:
            return

        try:
            # Flush pending CUDA work before the barrier so slow ranks don't
            # time out while fast ranks tear down process groups.
            torch.cuda.synchronize()
            torch.distributed.barrier()
        except Exception:
            Utils.inited = False
            return
        # Drop module-level caches that hold model-parallel process groups before
        # those groups are destroyed, so the next test cannot reuse an aborted
        # communicator.
        from megatron.core.transformer.moe.fused_a2a import reset_hybrid_ep_buffer

        reset_hybrid_ep_buffer()
        if FP8GlobalStateManager is not None:
            FP8GlobalStateManager.reset()
        # ps.destroy_model_parallel() only drops its references to the groups it
        # created. Retire them so they are destroyed when the test finishes;
        # otherwise every test leaks its NCCL communicators and their threads, and
        # a long bucket exhausts the process's memory-map limit. They cannot be
        # destroyed here: a test may re-initialize model parallelism and keep using
        # a group it captured earlier, for example in a ProcessGroupCollection.
        Utils.retired_process_groups.extend(
            g for g in (ps._global_process_group_list or []) if g is not None
        )
        Utils.release_model_parallel()
        Utils.inited = False
        torch.cuda.memory.empty_cache()

    @staticmethod
    def destroy_retired_process_groups():
        """Destroy the process groups retired by destroy_model_parallel()."""
        groups, Utils.retired_process_groups = Utils.retired_process_groups, []
        if not groups or not torch.distributed.is_initialized():
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        Utils.clear_dtensor_sharding_caches()
        live_groups = torch.distributed.distributed_c10d._world.pg_map
        for group in groups:
            if group in live_groups:
                torch.distributed.destroy_process_group(group)

    @staticmethod
    def clear_dtensor_sharding_caches():
        """Drop DTensor's cached sharding propagation results.

        DTensor caches output shardings keyed on value-equal DeviceMeshes, so a later
        test that builds a mesh with the same layout can receive placements that still
        reference an earlier test's mesh, and through it a destroyed process group.
        Both the Python and the native caches are per thread; this clears the calling
        thread's, which is where tests build and dispatch their DTensors.
        """
        try:
            from torch.distributed.tensor import DTensor
        except ImportError:
            return
        propagate = DTensor._op_dispatcher.sharding_propagator.propagate_op_sharding
        getattr(propagate, "cache", propagate).cache_clear()
        clear_native_cache = getattr(torch._C, "_clear_DTensor_sharding_propagator_cache", None)
        if clear_native_cache is not None:
            clear_native_cache()

    @staticmethod
    def release_model_parallel():
        """Tear down parallel_state and keep its NCCL groups for destroy_released_process_groups.

        What is built on the groups is released while they are alive: the state registered in
        PROCESS_GROUP_STATE_RELEASERS, then parallel_state's own (the NCCL EP context, MoonEP's and
        the symmetric-memory manager's windows, and the Gloo groups it destroys). parallel_state
        never destroys an NCCL group.
        """
        if Utils.destroy_nccl_process_groups and torch.distributed.is_initialized():
            for release in PROCESS_GROUP_STATE_RELEASERS:
                release()
            registered = _registered_process_groups()
            Utils.released_nccl_groups.extend(
                group
                for group in ps._global_process_group_list or ()
                if group in registered and torch.distributed.get_backend(group) == "nccl"
            )
        ps.destroy_model_parallel()

    @staticmethod
    def destroy_released_process_groups():
        """Destroy the NCCL groups released during the test that just ended."""
        groups, Utils.released_nccl_groups = Utils.released_nccl_groups, []
        registered = _registered_process_groups()
        for group in groups:
            if group in registered:
                torch.distributed.destroy_process_group(group)
        if groups and FP8GlobalStateManager is not None:
            # TE keeps each FP8 autocast's amax-reduction group and reduces over all of them at
            # the next autocast exit, which would reach the destroyed groups.
            FP8GlobalStateManager.reset()

    @staticmethod
    def initialize_model_parallel(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        virtual_pipeline_model_parallel_size=None,
        **kwargs,
    ):
        # Need to unset these variables to make sure previous
        # tests setting them doesn't interfere current test.
        clear_nvte_env_vars()

        if torch.distributed.is_initialized():
            # Groups from an earlier call (e.g. in setup_method) may still be live. Wait until every
            # rank has finished creating them before tearing them down: a rank that destroys a Gloo
            # group while its peers are still connecting to it fails them with "Connection closed
            # by peer", and the ranks fall out of step.
            torch.cuda.synchronize()
            torch.distributed.barrier()
        Utils.release_model_parallel()
        Utils.initialize_distributed()
        kwargs.setdefault("create_gloo_process_groups", Utils.create_gloo_process_groups)
        ag_groups = ps.initialize_model_parallel(
            tensor_model_parallel_size,
            pipeline_model_parallel_size,
            virtual_pipeline_model_parallel_size,
            **kwargs,
        )
        Utils.inited = True
        return ag_groups

    @staticmethod
    def pretrain_config_from_global_args(args: Namespace, model_class: Literal["gpt", "hybrid"]):
        if model_class == "gpt":
            model_cfg = gpt_config_from_args(args)
        elif model_class == "hybrid":
            model_cfg = hybrid_config_from_args(args)
        else:
            raise ValueError(
                f"MCore model type {model_class} not supported. Choose one of 'gpt' or 'hybrid'."
            )

        return pretrain_cfg_container_from_args(args, model_cfg)

    @staticmethod
    def fake_initialize_model_parallel(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        virtual_pipeline_model_parallel_size=None,
        expert_model_parallel_size=1,
    ):
        """Used for layer-wise UT as a proxy for NeMo-style intialization."""
        ps.set_tensor_model_parallel_world_size(tensor_model_parallel_size)
        ps.set_tensor_model_parallel_rank(0)

        ps.set_expert_model_parallel_world_size(expert_model_parallel_size)
        ps.set_expert_model_parallel_rank(0)
        if virtual_pipeline_model_parallel_size is not None:
            ps.set_virtual_pipeline_model_parallel_world_size(virtual_pipeline_model_parallel_size)
        ps.set_virtual_pipeline_model_parallel_rank(0)

        ps.set_pipeline_model_parallel_world_size(pipeline_model_parallel_size)


def sync_checkpoint_config(args):
    """Give the registered run config the checkpoint section these arguments describe.

    Checkpoint settings are owned by the run config's ``CheckpointConfig``, not by the argument
    namespace. Tests that still describe them on a namespace call this right before saving or
    loading, after their last write to ``args``; the section is returned for further edits.
    """
    from megatron.training.argument_utils import checkpoint_config_from_args
    from megatron.training.global_vars import get_run_config

    run_config = get_run_config()
    run_config.checkpoint = checkpoint_config_from_args(args)
    return run_config.checkpoint
