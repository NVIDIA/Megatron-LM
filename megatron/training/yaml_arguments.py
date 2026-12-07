# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Megatron arguments."""

import argparse
import dataclasses
import json
import os
import re
import types

import torch

try:
    import yaml

    HAVE_YAML = True
except ImportError:
    HAVE_YAML = False

from itertools import chain, starmap
from types import SimpleNamespace

import torch.nn.functional as F

from megatron.core.activations import squared_relu
from megatron.core.transformer import MLATransformerConfig, TransformerConfig
from megatron.core.utils import get_torch_version, is_torch_min_version
from megatron.training.argument_utils import (
    _mfsdp_v2_disables_pipeline_output_dealloc,
    _model_rng_config,
    warn_rank_0,
)

# Taken from https://stackoverflow.com/questions/65414773/parse-environment-variable-from-yaml-with-pyyaml
# Allows for yaml to use environment variables
env_pattern = re.compile(r".*?\${(.*?)}.*?")


def env_constructor(loader, node):
    value = loader.construct_scalar(node)
    for group in env_pattern.findall(value):
        assert os.environ.get(group) is not None, f"environment variable {group} in yaml not found"
        value = value.replace(f"${{{group}}}", os.environ.get(group))
    return value


if HAVE_YAML:
    yaml.add_implicit_resolver("!pathex", env_pattern)
    yaml.add_constructor("!pathex", env_constructor)


str_dtype_to_torch = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def validate_yaml(args, defaults={}):

    # This is for legacy script env var setting
    if type(args.data_path) is str:
        # If no white space its a single path
        split_data_path = args.data_path.split()
        if len(split_data_path) != 1:
            args.data_path = split_data_path

    # Tensor model parallel size.
    args.model_parallel.tensor_model_parallel_size = min(
        args.model_parallel.tensor_model_parallel_size, args.world_size
    )
    assert (
        args.world_size % args.model_parallel.tensor_model_parallel_size == 0
    ), 'world size' ' ({}) is not divisible by tensor model parallel size ({})'.format(
        args.world_size, args.model_parallel.tensor_model_parallel_size
    )
    # Pipeline model parallel size.
    args.model_parallel.pipeline_model_parallel_size = min(
        args.model_parallel.pipeline_model_parallel_size,
        (args.world_size // args.model_parallel.tensor_model_parallel_size),
    )
    args.model_parallel.transformer_pipeline_model_parallel_size = (
        args.model_parallel.pipeline_model_parallel_size - 1
        if args.account_for_embedding_in_pipeline_split
        else args.model_parallel.pipeline_model_parallel_size
    )
    # Checks.
    model_parallel_size = (
        args.model_parallel.pipeline_model_parallel_size
        * args.model_parallel.tensor_model_parallel_size
    )
    assert (
        args.world_size % (model_parallel_size * args.model_parallel.context_parallel_size) == 0
    ), (
        'world size ({}) is not divisible by tensor parallel size ({}) times '
        'pipeline parallel size ({}) times context parallel size ({})'.format(
            args.world_size,
            args.model_parallel.tensor_model_parallel_size,
            args.model_parallel.pipeline_model_parallel_size,
            args.model_parallel.context_parallel_size,
        )
    )

    # data_parallel_size is not in model parallel config
    args.data_parallel_size = args.world_size // (
        model_parallel_size * args.model_parallel.context_parallel_size
    )
    if args.rank == 0:
        print(
            'using world size: {}, data-parallel size: {}, '
            'context-parallel size: {}, '
            'tensor-model-parallel size: {}, '
            'pipeline-model-parallel size: {}'.format(
                args.world_size,
                args.data_parallel_size,
                args.model_parallel.context_parallel_size,
                args.model_parallel.tensor_model_parallel_size,
                args.model_parallel.pipeline_model_parallel_size,
            ),
            flush=True,
        )

    if args.model_parallel.tp_comm_overlap:
        assert (
            args.model_parallel.sequence_parallel == True
        ), 'Tensor parallel communication/GEMM overlap can happen only when sequence parallelism is enabled'

    # Set input defaults.
    for key in defaults:
        # For default to be valid, it should not be provided in the
        # arguments that are passed to the program. We check this by
        # ensuring the arg is set to None.
        if getattr(args, key, None) is not None:
            if args.rank == 0:
                print(
                    'WARNING: overriding default arguments for {key}:{v} \
                       with {key}:{v2}'.format(key=key, v=defaults[key], v2=getattr(args, key)),
                    flush=True,
                )
        else:
            setattr(args, key, defaults[key])

    # Batch size.
    assert args.micro_batch_size is not None
    assert args.micro_batch_size > 0
    is_global_batch_size_explicitly_specified = getattr(
        args, '_is_global_batch_size_explicitly_specified', args.global_batch_size is not None
    )
    if args.step_batch_size_schedule is not None and is_global_batch_size_explicitly_specified:
        raise ValueError('Cannot specify both --step-batch-size-schedule and --global-batch-size')
    if args.global_batch_size is None:
        args.global_batch_size = args.micro_batch_size * args.data_parallel_size
        if args.rank == 0:
            print('setting global batch size to {}'.format(args.global_batch_size), flush=True)
    assert args.global_batch_size > 0

    # Eval batch size.
    if getattr(args, 'eval_global_batch_size', None) is None:
        args.eval_global_batch_size = args.global_batch_size
    if getattr(args, 'eval_micro_batch_size', None) is None:
        args.eval_micro_batch_size = args.micro_batch_size
    assert (
        args.eval_global_batch_size % (args.eval_micro_batch_size * args.data_parallel_size) == 0
    ), (
        f"eval_global_batch_size ({args.eval_global_batch_size}) must be divisible by "
        f"eval_micro_batch_size ({args.eval_micro_batch_size}) * data_parallel_size ({args.data_parallel_size})"
    )

    # num_layers_per_virtual_pipeline_stage is not insde model parallel for checkpointing
    if args.num_layers_per_virtual_pipeline_stage is not None:
        # Mirror the two-branch check in arguments.py: with p2p communication
        # overlap enabled a pipeline-parallel size of 2 is fine, but without it
        # the size must exceed 2 to avoid issuing multiple p2p sends/recvs
        # between the same pair of ranks in one communication batch.
        if getattr(args.model_parallel, 'overlap_p2p_comm', False):
            assert args.model_parallel.pipeline_model_parallel_size > 1, (
                'When interleaved schedule is used, pipeline-model-parallel size '
                'should be greater than 1'
            )
        else:
            assert args.model_parallel.pipeline_model_parallel_size > 2, (
                'When interleaved schedule is used and p2p communication overlap is '
                'disabled, pipeline-model-parallel size should be greater than 2 to '
                'avoid having multiple p2p sends and recvs between same 2 ranks per '
                'communication batch'
            )
        assert (
            args.language_model.num_layers
            % args.model_parallel.transformer_pipeline_model_parallel_size
            == 0
        ), 'number of layers should be divisible by the pipeline parallel size'
        num_layers_per_pipeline_stage = (
            args.language_model.num_layers
            // args.model_parallel.transformer_pipeline_model_parallel_size
        )
        assert (
            num_layers_per_pipeline_stage % args.num_layers_per_virtual_pipeline_stage == 0
        ), 'number of layers per pipeline stage must be divisible number of layers per virtual pipeline stage'
        args.model_parallel.virtual_pipeline_model_parallel_size = (
            num_layers_per_pipeline_stage // args.num_layers_per_virtual_pipeline_stage
        )
    else:
        args.model_parallel.virtual_pipeline_model_parallel_size = None
        # Overlap P2P communication is disabled if not using the interleaved schedule.
        args.model_parallel.overlap_p2p_comm = False
        if args.rank == 0:
            print(
                'WARNING: Setting args.overlap_p2p_comm to False since non-interleaved '
                'schedule does not support overlapping p2p communication'
            )

    if args.overlap_param_gather:
        assert (
            args.use_distributed_optimizer
        ), '--overlap-param-gather only supported with distributed optimizer'
        assert (
            args.overlap_grad_reduce
        ), '--overlap-grad-reduce should be turned on when using --overlap-param-gather'

    # Parameters dtype.
    if args.model_parallel.fp16:
        assert not args.model_parallel.bf16
        args.model_parallel.params_dtype = torch.half
    if args.model_parallel.bf16:
        assert not args.model_parallel.fp16
        args.model_parallel.params_dtype = torch.bfloat16
        # bfloat16 requires gradient accumulation and all-reduce to
        # be done in fp32.
        if not args.accumulate_allreduce_grads_in_fp32:
            args.accumulate_allreduce_grads_in_fp32 = True
            if args.rank == 0:
                print(
                    'accumulate and all-reduce gradients in fp32 for ' 'bfloat16 data type.',
                    flush=True,
                )

    if args.rank == 0:
        print('using {} for parameters ...'.format(args.model_parallel.params_dtype), flush=True)

    if args.dataloader_type is None:
        args.dataloader_type = 'single'

    # Support for variable sequence lengths across batches/microbatches.
    # set it if the dataloader supports generation of variable sequence lengths
    # across batches/microbatches. Due to additional communication overhead
    # during pipeline parallelism, it should not be set if sequence length
    # is constant during training.
    args.model_parallel.variable_seq_lengths = False

    # Iteration-based training.
    if args.train_iters:
        # If we use iteration-based training, make sure the
        # sample-based options are off.
        assert args.train_samples is None, 'expected iteration-based training'
        assert args.lr_decay_samples is None, 'expected iteration-based learning rate decay'
        assert args.lr_warmup_samples == 0, 'expected iteration-based learning rate warmup'
        if args.lr_warmup_fraction is not None:
            assert (
                args.lr_warmup_iters == 0
            ), 'can only specify one of lr-warmup-fraction and lr-warmup-iters'

    # Sample-based training.
    if args.train_samples:
        # If we use sample-based training, make sure the
        # iteration-based options are off.
        assert args.train_iters is None, 'expected sample-based training'
        assert args.lr_decay_iters is None, 'expected sample-based learning rate decay'
        assert args.lr_warmup_iters == 0, 'expected sample-based learnig rate warmup'
        if args.lr_warmup_fraction is not None:
            assert args.lr_warmup_samples == 0, (
                'can only specify one of lr-warmup-fraction ' 'and lr-warmup-samples'
            )

    # How to handle this better
    if args.language_model.num_layers is not None:
        assert (
            args.encoder_num_layers is None
        ), 'cannot have both num-layers and encoder-num-layers specified'
        args.encoder_num_layers = args.language_model.num_layers
    else:
        assert (
            args.encoder_num_layers is not None
        ), 'either num-layers or encoder-num-layers should be specified'
        args.language_model.num_layers = args.encoder_num_layers

    # Check required arguments.
    # removed max_position_embeddings from reqs
    required_args = ['num_layers', 'hidden_size', 'num_attention_heads']
    for req_arg in required_args:
        _check_arg_is_not_none(args.language_model, req_arg)

    # Checks.
    if args.language_model.ffn_hidden_size is None:
        if args.language_model.activation_func == "swiglu":
            # reduce the dimnesion for MLP since projections happens on
            # two linear layers. this keeps the number of paramters in
            # the same ballpark as the counterpart with 4*h size
            # we keep it a multiple of 64, which means the actual tensor size
            # will be a multiple of 64 / tp_size
            args.language_model.ffn_hidden_size = (
                int((4 * args.language_model.hidden_size * 2 / 3) / 64) * 64
            )
        else:
            args.language_model.ffn_hidden_size = 4 * args.language_model.hidden_size

    if args.language_model.kv_channels is None:
        assert args.language_model.hidden_size % args.language_model.num_attention_heads == 0
        args.language_model.kv_channels = (
            args.language_model.hidden_size // args.language_model.num_attention_heads
        )

    # TODO: Implement arguments for encoder-decoder
    if args.seq_length is not None:
        assert args.encoder_seq_length is None
        args.encoder_seq_length = args.seq_length
    else:
        assert args.encoder_seq_length is not None
        args.seq_length = args.encoder_seq_length

    # max_position_embeddings sizes learned position tables, not RoPE inputs.
    if getattr(args, 'position_embedding_type', 'learned_absolute') == 'learned_absolute':
        if args.seq_length is not None:
            assert args.max_position_embeddings >= args.seq_length
        if args.decoder_seq_length is not None:
            assert args.max_position_embeddings >= args.decoder_seq_length
    elif args.max_position_embeddings < max(
        args.seq_length or 0,
        args.decoder_seq_length or 0,
        getattr(args.model_parallel, "max_seq_length_per_sample", None) or 0,
        getattr(args.language_model, "max_seq_length_per_sample", None) or 0,
    ):
        warn_rank_0(
            "max_position_embeddings is smaller than the run sequence length. RoPE/YaRN "
            "does not require a learned position table, but checkpoint/export context-length "
            "metadata retains max_position_embeddings; set it explicitly for the intended export."
        )
    if args.lr is not None:
        assert args.min_lr <= args.lr
    # Mixed precision checks.
    if args.fp16_lm_cross_entropy:
        assert args.fp16, 'lm cross entropy in fp16 only support in fp16 mode.'
    if args.language_model.fp32_residual_connection:
        assert (
            args.model_parallel.fp16 or args.model_parallel.bf16
        ), 'residual connection in fp32 only supported when using fp16 or bf16.'

    if (
        args.language_model.num_moe_experts is not None
        and args.language_model.moe_grouped_gemm
        and args.language_model.transformer_impl != "local"
    ):
        dc = torch.cuda.get_device_capability()
        assert dc[0] >= 8, "Unsupported compute capability for GroupedGEMM kernels."

    if args.weight_decay_incr_style == 'constant':
        assert args.start_weight_decay is None
        assert args.end_weight_decay is None
        args.start_weight_decay = args.weight_decay
        args.end_weight_decay = args.weight_decay
    else:
        assert args.start_weight_decay is not None
        assert args.end_weight_decay is not None

    # Persistent fused layer norm.
    if not is_torch_min_version("1.11.0a0"):
        args.language_model.persist_layer_norm = False
        if args.rank == 0:
            print(
                'Persistent fused layer norm kernel is supported from '
                'pytorch v1.11 (nvidia pytorch container paired with v1.11). '
                'Defaulting to no_persist_layer_norm=True'
            )

    # Activation recomputing.
    if args.language_model.distribute_saved_activations:
        assert args.model_parallel.tensor_model_parallel_size > 1, (
            'can distribute ' 'recomputed activations only across tensor model ' 'parallel groups'
        )
        assert args.language_model.recompute_granularity == 'full', (
            'distributed recompute activations is only ' 'application to full recompute granularity'
        )
        assert args.language_model.recompute_method is not None, (
            'for distributed recompute activations to work you ' 'need to use a recompute method '
        )
        assert is_torch_min_version("1.10.0a0"), (
            'distributed recompute activations are supported for pytorch '
            'v1.10 and above (Nvidia Pytorch container >= 21.07). Current '
            f'pytorch version is v{get_torch_version()}.'
        )

    if args.language_model.recompute_granularity == 'selective':
        assert args.language_model.recompute_method is None, (
            'recompute method is not yet supported for ' 'selective recomputing granularity'
        )

    # disable sequence parallelism when tp=1
    # to avoid change in numerics when
    # sequence_parallelism is enabled.
    if args.model_parallel.tensor_model_parallel_size == 1:
        args.model_parallel.sequence_parallel = False

    if os.environ.get('CUDA_DEVICE_MAX_CONNECTIONS') != "1":
        if args.model_parallel.sequence_parallel:
            raise RuntimeError(
                "Using sequence parallelism requires setting the environment variable "
                "CUDA_DEVICE_MAX_CONNECTIONS to 1"
            )

    # MoE Spec check
    if args.language_model.num_moe_experts is not None:
        if args.model_parallel.tensor_model_parallel_size > 1:
            assert (
                args.model_parallel.sequence_parallel
            ), "When using MoE and tensor parallelism, sequence parallelism must be used."

    # Expert parallelism check
    if args.model_parallel.expert_model_parallel_size > 1:
        assert (
            args.language_model.num_moe_experts is not None
        ), "num_experts must be non None to use expert model parallelism"
        assert (
            args.language_model.num_moe_experts % args.model_parallel.expert_model_parallel_size
            == 0
        ), "Number of experts should be a multiple of expert model parallel_size."
        assert (
            not args.model_parallel.fp16
        ), "Expert parallelism is not supported with fp16 training."

    # Print arguments.
    _print_args("arguments", args)

    # TODO: Added as much of the global initialization requires the model parallel arguments
    args = SimpleNamespace(**args.__dict__, **args.model_parallel.__dict__)
    args = SimpleNamespace(**args.__dict__, **args.language_model.__dict__)
    # For GPT Layer spec in pretrain_gpt
    args.num_experts = args.language_model.num_moe_experts

    return args


def _print_args(title, args):
    """Print arguments."""
    if args.rank == 0:
        print(f'------------------------ {title} ------------------------', flush=True)
        str_list = []
        for arg in vars(args):
            dots = '.' * (48 - len(arg))
            str_list.append('  {} {} {}'.format(arg, dots, getattr(args, arg)))
        for arg in sorted(str_list, key=lambda x: x.lower()):
            print(arg, flush=True)
        print(f'-------------------- end of {title} ---------------------', flush=True)


def core_config_from_args(args, dataclass=TransformerConfig):
    """Builds core config object from namespace args from given dataclass

    Raises exception if argument missing in args

    Args:
        args(SimpleNamespace, optional): Namespace to pull argument values from
        dataclass (dataclass, optional): Core dataclass config to pull argument names from


    Returns:
        SimpleNamespace: The returned namespace to build core config from
    """
    kw_args = {}
    for f in dataclasses.fields(dataclass):
        if hasattr(args, f.name):
            kw_args[f.name] = getattr(args, f.name)
        else:
            raise Exception(f"Missing argument {f.name} for {str(dataclass)} config")
    return kw_args


def _check_arg_is_not_none(args, arg):
    assert getattr(args, arg) is not None, '{} argument is None'.format(arg)


def core_transformer_config_from_yaml(args, transfomer_key="language_model"):
    rng = _model_rng_config(args)
    # Read the distributed-init args before the rebind below hides them.
    disable_pipeline_output_dealloc = _mfsdp_v2_disables_pipeline_output_dealloc(args)
    execution_bound = getattr(args.model_parallel, "max_seq_length_per_sample", None)
    if execution_bound is None:
        execution_bound = getattr(getattr(args, transfomer_key), "max_seq_length_per_sample", None)
    if execution_bound is None:
        execution_bound = getattr(args, "seq_length", None)
    # Combine transfomer config with model parallel args
    args = SimpleNamespace(**vars(getattr(args, transfomer_key)), **vars(args.model_parallel))
    # Translate args to core transformer configuration
    kw_args = core_config_from_args(args, TransformerConfig)
    kw_args['max_seq_length_per_sample'] = execution_bound

    # Hardcoded
    kw_args['deallocate_pipeline_outputs'] = not disable_pipeline_output_dealloc
    kw_args['pipeline_dtype'] = kw_args['params_dtype']
    kw_args['batch_p2p_comm'] = not args.overlap_p2p_comm

    assert args.activation_func in [
        "swiglu",
        "squaredrelu",
        "gelu",
    ], f"{args.activation_func} is not a supported activation function"
    if args.activation_func == "swiglu":
        kw_args['activation_func'] = F.silu
        kw_args['gated_linear_unit'] = True
        kw_args['bias_activation_fusion'] = args.bias_swiglu_fusion
    elif args.activation_func == "squaredrelu":
        kw_args['activation_func'] = squared_relu
    elif args.activation_func == "gelu":
        kw_args['activation_func'] = F.gelu
        if args.add_bias_linear:
            kw_args['bias_activation_fusion'] = False
        else:
            kw_args['bias_activation_fusion'] = args.bias_activation_fusion

    if args.init_method == "xavier_uniform":
        kw_args['init_method'] = torch.nn.init.xavier_uniform_
        kw_args['scaled_init_method'] = torch.nn.init.xavier_uniform_
    if args.embedding_init_method == "xavier_uniform":
        kw_args['embedding_init_method'] = torch.nn.init.xavier_uniform_

    # Return Transformer config.
    if getattr(args, "multi_latent_attention", False):
        config = MLATransformerConfig(**kw_args)
    else:
        config = TransformerConfig(**kw_args)
    rng.finalize_model_config(config)
    return config


def parse_yaml_args(parser, ignore_unknown_args=False):
    """Parse grouped YAML options with the same defaults and checks as the CLI.

    Sections organize existing option names; they do not define a second model
    schema. Keys use underscores in place of CLI hyphens. Explicit CLI values
    override YAML values. This is separate from the legacy language_model YAML
    format and the serialized typed run_config.yaml.
    """
    import sys

    argv = sys.argv[1:]
    parse = parser.parse_known_args if ignore_unknown_args else parser.parse_args

    def finish(tokens):
        result = parse(tokens)
        return result[0] if ignore_unknown_args else result

    # Help must work without opening a config file or satisfying required options.
    if "-h" in argv or "--help" in argv:
        return finish(argv)

    selection_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selection_parser.add_argument("--yaml-cfg")
    selection, _ = selection_parser.parse_known_args(argv)
    if selection.yaml_cfg is None:
        return finish(argv)
    if not HAVE_YAML:
        raise ImportError("PyYAML is required for --yaml-cfg; install pyyaml.")

    class UniqueKeyLoader(yaml.SafeLoader):
        """Reject duplicate keys instead of silently keeping the last value."""

        def construct_mapping(self, node, deep=False):
            self.flatten_mapping(node)
            result = {}
            for key_node, value_node in node.value:
                key = self.construct_object(key_node, deep=deep)
                if not isinstance(key, str):
                    raise ValueError("YAML option and section names must be strings")
                if key in result:
                    raise ValueError(f"Duplicate YAML key: {key!r}")
                result[key] = self.construct_object(value_node, deep=deep)
            return result

    try:
        with open(selection.yaml_cfg, "r") as stream:
            config = yaml.load(stream, Loader=UniqueKeyLoader)
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(f"Cannot read --yaml-cfg {selection.yaml_cfg!r}: {error}")

    sections = {"model", "data", "noise", "training", "parallel", "checkpoint", "logging"}
    if not isinstance(config, dict):
        parser.error("--yaml-cfg must contain a mapping of argument sections")
    unknown_sections = config.keys() - sections
    if unknown_sections:
        parser.error(f"Unknown YAML sections: {sorted(unknown_sections)}")
    options = {
        option: action
        for action in parser._actions
        for option in action.option_strings
        if option.startswith("--")
    }
    tokens = []
    seen = {}
    for section, values in config.items():
        if not isinstance(values, dict):
            parser.error(f"YAML section {section!r} must be a mapping")
        for name, value in values.items():
            if not name.isidentifier():
                parser.error(f"YAML key {section}.{name} must use an underscore option name")
            option = "--" + name.replace("_", "-")
            action = options.get(option)
            if action is None or option in ("--help", "--yaml-cfg"):
                parser.error(f"Unsupported YAML option {section}.{name}")
            if action.dest in seen:
                parser.error(
                    f"YAML options {seen[action.dest]} and {section}.{name} "
                    "configure the same argument"
                )
            seen[action.dest] = f"{section}.{name}"
            if isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
                if not isinstance(value, bool):
                    parser.error(f"YAML option {section}.{name} must be a boolean")
                if value:
                    tokens.append(option)
                else:
                    # False means the inverse of this flag, including --no-* flags.
                    # An explicit CLI flag still overrides this YAML default.
                    parser.set_defaults(**{action.dest: not action.const})
                continue
            if not isinstance(action, argparse._StoreAction):
                parser.error(
                    f"YAML option {section}.{name} requires an unsupported argparse action"
                )
            items = value if isinstance(value, list) else [value]
            if any(
                isinstance(item, bool) or not isinstance(item, (str, int, float)) for item in items
            ):
                parser.error(
                    f"YAML option {section}.{name} requires scalar values or a scalar list"
                )
            if action.nargs is None:
                if isinstance(value, list):
                    parser.error(f"YAML option {section}.{name} requires one scalar value")
                tokens.append(f"{option}={value}")
            else:
                if not isinstance(value, list):
                    parser.error(f"YAML option {section}.{name} requires a list")
                tokens.extend([option, *(str(item) for item in items)])
    return finish(tokens + argv)


def load_yaml(yaml_path):
    print(f"warning using experimental yaml arguments feature, argparse arguments will be ignored")
    if not HAVE_YAML:
        raise ImportError(
            "PyYAML is required to load YAML arguments. " "Install via `pip install pyyaml`."
        )
    with open(yaml_path, "r") as f:
        config = yaml.safe_load(f)
        # Convert to nested namespace
        config_namespace = json.loads(
            json.dumps(config), object_hook=lambda item: SimpleNamespace(**item)
        )
        # Add config location to namespace
        config_namespace.yaml_cfg = yaml_path
        config_namespace._is_global_batch_size_explicitly_specified = (
            getattr(config_namespace, "global_batch_size", None) is not None
        )
        return config_namespace
