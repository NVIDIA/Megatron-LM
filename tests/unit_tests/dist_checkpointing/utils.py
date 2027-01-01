# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from functools import partial
from typing import Any, Callable, Tuple, Union
from unittest import mock

import torch

from megatron.core.models.gpt import GPTModel
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_local_spec,
    get_gpt_layer_with_transformer_engine_spec,
)
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.optimizer.optimizer import ChainedOptimizer
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel import model_parallel_cuda_manual_seed
from megatron.core.transformer import TransformerConfig
from megatron.core.utils import unwrap_model
from megatron.training.argument_utils import get_megatron_ddp_config
from megatron.training.arguments import parse_args
from megatron.training.global_vars import get_run_config, is_run_config_initialized
from megatron.training.training import get_model
from tests.unit_tests.test_utilities import sync_checkpoint_config

try:
    from nvidia_resiliency_ext.checkpointing.async_ckpt.cached_metadata_filesystem_reader import (
        CachedMetadataFileSystemReader,
    )

    HAVE_NVRX = True
except ModuleNotFoundError:
    HAVE_NVRX = False


NUM_LAYERS = 8
HIDDEN_SIZE = 16
NUM_ATTENTION_HEADS = 8


def initialize_gpt_model(
    pre_process=True, post_process=True, seed=0, use_glu=True, **config_kwargs
):
    # These kwargs are passed through training.get_model for model construction,
    # but are not part of TransformerConfig; strip them before building config.
    config_kwargs.pop("pg_collection", None)
    config_kwargs.pop("config", None)

    torch.manual_seed(seed)
    model_parallel_cuda_manual_seed(seed)

    default_config_kwargs = dict(
        num_layers=NUM_LAYERS,
        hidden_size=HIDDEN_SIZE,
        num_attention_heads=NUM_ATTENTION_HEADS,
        use_cpu_initialization=True,
        bf16=True,
    )
    default_config_kwargs.update(**config_kwargs)
    transformer_config = TransformerConfig(**default_config_kwargs, gated_linear_unit=use_glu)
    model = GPTModel(
        config=transformer_config,
        transformer_layer_spec=get_gpt_layer_local_spec(),
        vocab_size=128,
        max_sequence_length=4,
        pre_process=pre_process,
        post_process=post_process,
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
    )

    with torch.no_grad():
        for p in model.parameters():
            p.random_()
    return model


def initialize_quantized_gpt_model(
    pre_process=True, post_process=True, seed=0, precision='fp8', recipe='delayed', **config_kwargs
):
    """Small Transformer Engine GPT model whose GEMM weights keep quantized storage.

    ``precision='fp8'`` uses ``fp8_param`` (Float8Tensor / MXFP8Tensor depending on ``recipe``),
    ``precision='fp4'`` uses ``fp4_param`` (NVFP4Tensor). Both are stored as torch.uint8 by the
    DDP buffers, next to the bf16 buffer holding embeddings, norms and other non-GEMM params.
    Quantized params are left at their init values: an in-place ``random_`` would replace the
    quantized storage. Dims are multiples of 64 so every quantized block constraint holds.
    """
    from megatron.core.fp8_utils import is_float8tensor

    try:
        from megatron.core.fp4_utils import is_nvfp4tensor
    except ImportError:  # pragma: no cover - older trees without NVFP4 support

        def is_nvfp4tensor(tensor):
            return False

    # These kwargs are passed through training.get_model for model construction,
    # but are not part of TransformerConfig; strip them before building config.
    config_kwargs.pop("pg_collection", None)
    config_kwargs.pop("config", None)
    torch.manual_seed(seed)
    model_parallel_cuda_manual_seed(seed)
    if precision == 'fp8':
        quantization_kwargs = dict(fp8='e4m3', fp8_recipe=recipe, fp8_param=True)
    elif precision == 'fp4':
        quantization_kwargs = dict(fp4='e2m1', fp4_recipe=recipe, fp4_param=True)
    else:
        raise ValueError(f'Unsupported precision {precision!r}')
    default_config_kwargs = dict(
        num_layers=2,
        hidden_size=128,
        num_attention_heads=8,
        kv_channels=16,
        ffn_hidden_size=256,
        use_cpu_initialization=False,
        params_dtype=torch.bfloat16,
        bf16=True,
        add_bias_linear=False,
        **quantization_kwargs,
    )
    default_config_kwargs.update(**config_kwargs)
    transformer_config = TransformerConfig(**default_config_kwargs, gated_linear_unit=True)
    model = GPTModel(
        config=transformer_config,
        transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(),
        vocab_size=128,
        max_sequence_length=4,
        pre_process=pre_process,
        post_process=post_process,
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
    )
    with torch.no_grad():
        for p in model.parameters():
            if not (is_float8tensor(p) or is_nvfp4tensor(p)):
                p.random_()
    return model


def initialize_moe_model(
    pre_process=True,
    post_process=True,
    seed=0,
    use_glu=True,
    use_sp=False,
    use_te=False,
    use_grouped_mlp=False,
    **config_kwargs,
):
    # These kwargs are passed through training.get_model for model construction,
    # but are not part of TransformerConfig; strip them before building config.
    config_kwargs.pop("pg_collection", None)
    config_kwargs.pop("config", None)

    torch.manual_seed(seed)
    model_parallel_cuda_manual_seed(seed)
    expert_num = 8

    default_config_kwargs = dict(
        num_layers=8,
        hidden_size=16,
        num_attention_heads=8,
        use_cpu_initialization=True,
        num_moe_experts=expert_num,
        moe_token_dispatcher_type="alltoall",
        sequence_parallel=use_sp,
        moe_grouped_gemm=use_grouped_mlp,
        add_bias_linear=False,
    )
    default_config_kwargs.update(**config_kwargs)
    transformer_config = TransformerConfig(**default_config_kwargs, gated_linear_unit=use_glu)
    if use_te:
        spec = get_gpt_layer_with_transformer_engine_spec(
            num_experts=expert_num, moe_grouped_gemm=use_grouped_mlp
        )
    else:
        spec = get_gpt_layer_local_spec(num_experts=expert_num, moe_grouped_gemm=use_grouped_mlp)
    model = GPTModel(
        config=transformer_config,
        transformer_layer_spec=spec,
        vocab_size=128,
        max_sequence_length=4,
        pre_process=pre_process,
        post_process=post_process,
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
    )

    model.bfloat16()
    with torch.no_grad():
        for p in model.parameters():
            p.random_()
    return model


def init_basic_mock_args(args, tp, pp, bf16=True):
    args.data_parallel_random_init = False
    args.virtual_pipeline_model_parallel_size = None
    args.fp16 = False
    args.bf16 = bf16
    args.accumulate_allreduce_grads_in_fp32 = False
    args.overlap_grad_reduce = False
    args.overlap_param_gather_with_optimizer_step = False
    args.fp8_param_gather = False
    args.use_distributed_optimizer = True
    args.ddp_bucket_size = None
    args.check_for_nan_in_loss_and_grad = False
    args.ddp_average_in_collective = False
    args.tensor_model_parallel_size = tp
    args.pipeline_model_parallel_size = pp
    args.enable_ft_package = False
    args.use_torch_fsdp2 = False
    args.init_model_with_meta_device = False
    return args


def init_checkpointing_mock_args(args, ckpt_dir, fully_parallel=False):
    args.non_persistent_global_ckpt_dir = None
    args.non_persistent_ckpt_type = None
    args.save = ckpt_dir
    args.load = ckpt_dir
    args.pretrained_checkpoint = None
    args.ckpt_fully_parallel_save = fully_parallel
    args.ckpt_fully_parallel_load = fully_parallel
    args.async_save = False
    args.use_dist_ckpt = True
    args.ckpt_format = 'torch_dist'
    args.no_save_optim = False
    args.no_save_rng = False
    args.ckpt_assume_constant_structure = False
    args.ckpt_load_validate_sharding_integrity = True
    args.log_progress = False
    args.auto_detect_ckpt_format = False
    args.exit_on_missing_checkpoint = False
    args.finetune = False
    args.consumed_train_samples = 0
    args.skipped_train_samples = 0
    args.consumed_valid_samples = 0
    args.no_load_optim = False
    args.no_load_rng = False
    args.dist_ckpt_strictness = 'assume_ok_unexpected'
    args.add_position_embedding = True
    args.vocab_file = False
    args.num_layers = NUM_LAYERS
    args.hidden_size = HIDDEN_SIZE
    args.num_attention_heads = NUM_ATTENTION_HEADS
    args.ckpt_step = None
    args.use_megatron_fsdp = False
    args.dist_ckpt_optim_fully_reshardable = False
    args.distrib_optim_fully_reshardable_mem_efficient = False
    args.phase_transition_iterations = None
    # The registered run config owns these settings; tests that write to args afterwards call
    # sync_checkpoint_config(args) again before saving or loading.
    sync_checkpoint_config(args)
    # Clear the metadata cache to avoid contamination between tests

    if HAVE_NVRX:
        CachedMetadataFileSystemReader.clear_metadata_cache()
    else:
        raise ModuleNotFoundError('`nvidia-resiliency-ext` should be installed to run this test.')


def _sync_run_config_optimizer_flags(
    use_distributed_optimizer, use_layer_wise, param_layout='padded'
):
    """Make the run config describe the optimizer the test is about to build.

    Checkpoint saving derives the optimizer sharding metadata from the run config, not from args,
    and get_model() wraps DDP for the run config's parameter layout.
    """
    if is_run_config_initialized():
        optimizer_cfg = get_run_config().optimizer
        optimizer_cfg.use_distributed_optimizer = use_distributed_optimizer
        optimizer_cfg.use_layer_wise_distributed_optimizer = use_layer_wise
        optimizer_cfg.layer_wise_param_layout = param_layout


def setup_model_and_optimizer(
    seed,
    tp,
    pp,
    initialize_fn=initialize_gpt_model,
    bf16=True,
    dist_opt=True,
    optimizer='adam',
    param_layout='padded',
    muon_scalar_optimizer='adam',
    chunked_optimizer_state_offload=False,
    optimizer_state_offload_chunk_size_mb=0,
    optimizer_state_offload_fraction=1.0,
    use_precision_aware_optimizer=False,
    initialize_optimizer_state=True,
    cp=1,
    ep=1,
    etp=1,
    use_megatron_fsdp=False,
    ddp_num_buckets=None,
    ddp_pad_buckets_for_high_nccl_busbw=False,
    grad_reduce_in_fp32=False,
    fp8_param_gather=False,
    fp4_param_gather=False,
    reuse_grad_buf_for_mxfp8_param_ag=False,
):
    optimizer_type = optimizer
    use_layer_wise = False
    if optimizer_type == 'dist_muon':
        optimizer = 'muon'
        use_layer_wise = True
    if optimizer_type in ('muon', 'dist_muon') and dist_opt:
        use_layer_wise = True

    ddp_use_dist_opt = dist_opt
    ddp_use_layer_wise = use_layer_wise

    mock_args = parse_args(ignore_unknown_args=True)
    with mock.patch('megatron.training.training.get_args', new=lambda: mock_args):
        init_basic_mock_args(mock_args, tp, pp, bf16=bf16)
        mock_args.accumulate_allreduce_grads_in_fp32 = grad_reduce_in_fp32
        mock_args.fp8_param_gather = fp8_param_gather
        mock_args.fp4_param_gather = fp4_param_gather
        # MXFP8 params cannot be re-pointed into the grad buffer (TE has no replace_raw_data for
        # MXFP8Tensor); production keeps them out of it with this flag.
        mock_args.reuse_grad_buf_for_mxfp8_param_ag = reuse_grad_buf_for_mxfp8_param_ag
        if ddp_num_buckets is not None:
            # resolve_ddp_bucket_size() forces a single bucket unless grad reduction
            # overlaps, so both knobs are needed to actually split the grad buffer.
            mock_args.ddp_num_buckets = ddp_num_buckets
            mock_args.overlap_grad_reduce = True
        mock_args.ddp_pad_buckets_for_high_nccl_busbw = ddp_pad_buckets_for_high_nccl_busbw
        mock_args.context_parallel_size = cp
        mock_args.expert_model_parallel_size = ep
        mock_args.expert_tensor_parallel_size = etp
        mock_args.use_megatron_fsdp = use_megatron_fsdp
        mock_args.data_parallel_sharding_strategy = (
            'optim_grads_params' if use_megatron_fsdp else 'no_shard'
        )
        if use_megatron_fsdp:
            # parse_args() leaves these as CLI strings until validate_args()
            # maps them to the torch.dtype values expected by Megatron-FSDP.
            mock_args.megatron_fsdp_main_params_dtype = torch.float32
            mock_args.megatron_fsdp_main_grads_dtype = None
            mock_args.megatron_fsdp_grad_comm_dtype = None
        mock_args.gradient_accumulation_fusion = False
        mock_args.use_distributed_optimizer = ddp_use_dist_opt
        mock_args.use_layer_wise_distributed_optimizer = ddp_use_layer_wise
        if ddp_use_layer_wise:
            mock_args.optimizer = optimizer
        # get_model reads the layer-wise flag from the run config to tag params for DDP
        # buffer routing, so the run config must be in sync before the model is built.
        _sync_run_config_optimizer_flags(ddp_use_dist_opt, ddp_use_layer_wise, param_layout)
        ddp_config = get_megatron_ddp_config(mock_args, use_torch_fsdp2=mock_args.use_torch_fsdp2)
        # Checkpoint loading must use the same DDP settings as the model wrapper.
        get_run_config().ddp = ddp_config
        model = get_model(
            partial(
                initialize_fn,
                seed=seed,
                tensor_model_parallel_size=tp,
                pipeline_model_parallel_size=pp,
                pipeline_dtype=torch.bfloat16,
                context_parallel_size=cp,
                expert_model_parallel_size=ep,
                expert_tensor_parallel_size=etp,
                bf16=bf16,
            ),
            config=TransformerConfig(
                num_layers=NUM_LAYERS,
                hidden_size=HIDDEN_SIZE,
                num_attention_heads=NUM_ATTENTION_HEADS,
                tensor_model_parallel_size=tp,
                pipeline_model_parallel_size=pp,
                pipeline_dtype=torch.bfloat16,
                context_parallel_size=cp,
                expert_model_parallel_size=ep,
                expert_tensor_parallel_size=etp,
                num_moe_experts=ep if ep > 1 else None,
                moe_token_dispatcher_type="alltoall",
                add_bias_linear=False,
                sequence_parallel=tp > 1 and ep > 1,
                bf16=bf16,
            ),
            ddp_config=ddp_config,
        )

    get_run_config().model.transformer = unwrap_model(model)[0].config
    config = OptimizerConfig(
        bf16=bf16,
        params_dtype=torch.bfloat16 if bf16 else torch.float,
        use_distributed_optimizer=ddp_use_dist_opt,
        use_layer_wise_distributed_optimizer=use_layer_wise,
        layer_wise_param_layout=param_layout,
        optimizer=optimizer,
        muon_scalar_optimizer=muon_scalar_optimizer,
        # Must match the DDP setting (the distributed optimizer checks it).
        reuse_grad_buf_for_mxfp8_param_ag=ddp_config.reuse_grad_buf_for_mxfp8_param_ag,
        chunked_optimizer_state_offload=chunked_optimizer_state_offload,
        optimizer_state_offload_chunk_size_mb=optimizer_state_offload_chunk_size_mb,
        optimizer_state_offload_fraction=optimizer_state_offload_fraction,
        use_precision_aware_optimizer=use_precision_aware_optimizer,
    )
    if use_megatron_fsdp:
        # The FSDP DTensor sharded-state path may materialize missing optimizer
        # slots with a dummy step, which requires a concrete learning rate.
        config.lr = 1.0e-3

    if optimizer_type in ('muon', 'dist_muon'):
        config.lr = 0.0
    elif optimizer_type == 'lion':
        config.lr = 1e-4
    config.finalize_optimizer_config()
    optimizer = get_megatron_optimizer(config, model)

    torch.manual_seed(seed + 1)
    model_parallel_cuda_manual_seed(seed + 1)

    def _init_states(optimizer):
        # In hybrid LayerWise + DistOpt mode the top-level ChainedOptimizer
        # wraps another ChainedOptimizer (LayerWise) alongside DistOpt; recurse
        # so the Muon Float16 sub-optimizers inside LayerWise still get their
        # state seeded. Optimizers without ``init_state_fn`` (DistOpt) seed
        # their state elsewhere and are skipped here.
        if isinstance(optimizer, ChainedOptimizer):
            for child_optimizer in optimizer.chained_optimizers:
                _init_states(child_optimizer)
            return
        if not hasattr(optimizer, 'init_state_fn'):
            return
        if not hasattr(optimizer, 'optimizer'):
            optimizer.init_state_fn(optimizer)
        else:
            optimizer.init_state_fn(optimizer.optimizer, optimizer.config)

    if initialize_optimizer_state:
        if isinstance(optimizer, ChainedOptimizer):
            _init_states(optimizer)
        else:
            if hasattr(optimizer, 'optimizer_state_keys'):
                state_keys = optimizer.optimizer_state_keys
            else:
                state_keys = ("exp_avg", "exp_avg_sq")
            for group in optimizer.optimizer.param_groups:
                for p in group['params']:
                    if len(optimizer.optimizer.state[p]) == 0:
                        for key in state_keys:
                            optimizer.optimizer.state[p][key] = torch.rand_like(p.data)

    # Megatron-FSDP owns the model/main-parameter synchronization and its
    # DistributedOptimizer intentionally does not implement this legacy copy.
    if not use_megatron_fsdp:
        optimizer.reload_model_params()
    if chunked_optimizer_state_offload:
        optimizer.offload_optimizer_state_for_forward()
    if HAVE_NVRX:
        CachedMetadataFileSystemReader.clear_metadata_cache()
    else:
        raise ModuleNotFoundError('`nvidia-resiliency-ext` should be installed to run this test.')
    return unwrap_model(model), optimizer


def find_matching_values(
    x: Union[dict, list], predicate: Callable[[Any], bool]
) -> Tuple[Union[dict, list], Union[dict, list]]:
    """Return matching values in a single list

    Args:
        x (Union[dict, list]) : state dict to process. Top-level argument must be a dict or list
        predicate (object -> bool): determines matching values
    """

    matching_vals = []
    if hasattr(x, 'values') and callable(getattr(x, 'values')):
        values = x.values()
    elif isinstance(x, list):
        values = x
    else:
        raise ValueError(f'Unexpected top-level object type: {type(x)}')
    for v in values:
        if isinstance(v, (list, dict)):
            matching_vals += find_matching_values(v, predicate)
        elif predicate(v):
            matching_vals.append(v)
    return matching_vals


def setup_moe_model_and_optimizer(
    seed,
    tp,
    pp,
    ep,
    initialize_fn=initialize_moe_model,
    bf16=True,
    dist_opt=True,
    use_te=False,
    use_grouped_mlp=False,
    use_glu=False,
    optimizer='adam',
    param_layout='padded',
):
    optimizer_type = optimizer
    use_layer_wise = False
    if optimizer_type == 'dist_muon':
        optimizer = 'muon'
        use_layer_wise = True
    if optimizer_type in ('muon', 'dist_muon') and dist_opt:
        use_layer_wise = True

    ddp_use_dist_opt = dist_opt
    ddp_use_layer_wise = use_layer_wise

    mock_args = parse_args(ignore_unknown_args=True)
    with mock.patch('megatron.training.training.get_args', new=lambda: mock_args):
        init_basic_mock_args(mock_args, tp, pp, bf16=bf16)
        mock_args.use_distributed_optimizer = ddp_use_dist_opt
        mock_args.use_layer_wise_distributed_optimizer = ddp_use_layer_wise
        if ddp_use_layer_wise:
            mock_args.optimizer = optimizer
        # get_model reads the layer-wise flag from the run config to tag params for DDP
        # buffer routing, so the run config must be in sync before the model is built.
        _sync_run_config_optimizer_flags(ddp_use_dist_opt, ddp_use_layer_wise, param_layout)
        model = get_model(
            partial(
                initialize_fn,
                seed=seed,
                tensor_model_parallel_size=tp,
                pipeline_model_parallel_size=pp,
                pipeline_dtype=torch.bfloat16,
                expert_model_parallel_size=ep,
                use_sp=(tp > 1 and ep > 1),
                use_te=use_te,
                use_grouped_mlp=use_grouped_mlp,
                use_glu=use_glu,
                bf16=bf16,
            ),
            config=TransformerConfig(
                num_layers=NUM_LAYERS,
                hidden_size=HIDDEN_SIZE,
                num_attention_heads=NUM_ATTENTION_HEADS,
                tensor_model_parallel_size=tp,
                pipeline_model_parallel_size=pp,
                pipeline_dtype=torch.bfloat16,
                expert_model_parallel_size=ep,
                num_moe_experts=8,
                moe_token_dispatcher_type="alltoall",
                add_bias_linear=False,
                sequence_parallel=tp > 1 and ep > 1,
                bf16=bf16,
            ),
            ddp_config=get_megatron_ddp_config(
                mock_args, use_torch_fsdp2=mock_args.use_torch_fsdp2
            ),
        )

    get_run_config().model.transformer = unwrap_model(model)[0].config
    config = OptimizerConfig(
        bf16=bf16,
        params_dtype=torch.bfloat16 if bf16 else torch.float,
        use_distributed_optimizer=ddp_use_dist_opt,
        use_layer_wise_distributed_optimizer=use_layer_wise,
        layer_wise_param_layout=param_layout,
        optimizer=optimizer,
    )

    if optimizer_type in ('muon', 'dist_muon'):
        config.lr = 0.0
    config.finalize_optimizer_config()
    optimizer = get_megatron_optimizer(config, model)

    torch.manual_seed(seed + 1)
    model_parallel_cuda_manual_seed(seed + 1)

    if optimizer_type in ('muon', 'dist_muon'):

        def _init_states(opt):
            # The padded and compact layouts nest LayerWise next to a DistOpt sibling, which
            # seeds its state elsewhere.
            if isinstance(opt, ChainedOptimizer):
                for child_optimizer in opt.chained_optimizers:
                    _init_states(child_optimizer)
            elif hasattr(opt, 'init_state_fn'):
                opt.init_state_fn(opt.optimizer if hasattr(opt, 'optimizer') else opt)

        _init_states(optimizer)
    else:
        for opt in optimizer.chained_optimizers:
            for group in opt.param_groups:
                for p in group['params']:
                    if len(opt.state[p]) == 0:
                        opt.state[p]['exp_avg'] = torch.rand_like(p.data)
                        opt.state[p]['exp_avg_sq'] = torch.rand_like(p.data)

    optimizer.reload_model_params()
    if HAVE_NVRX:
        CachedMetadataFileSystemReader.clear_metadata_cache()
    else:
        raise ModuleNotFoundError('`nvidia-resiliency-ext` should be installed to run this test.')
    return unwrap_model(model), optimizer
