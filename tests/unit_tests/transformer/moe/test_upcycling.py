# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
import os
import sys

import pytest
import torch
import torch.distributed
import torch.nn.functional as F

from megatron.core import mpu
from megatron.core.activations import squared_relu
from megatron.core.enums import ModelType
from megatron.core.extensions.transformer_engine import HAVE_TE
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_local_spec,
    get_gpt_layer_with_transformer_engine_spec,
)
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.num_microbatches_calculator import destroy_num_microbatches_calculator
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.mlp import MLP, MLPSubmodules
from megatron.core.transformer.moe import upcycling_utils
from megatron.core.transformer.moe.experts import SequentialMLP, TEGroupedMLP
from megatron.core.transformer.moe.moe_layer import MoELayer, MoESubmodules
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import (
    TransformerLayer,
    TransformerLayerSubmodules,
)
from megatron.core.utils import (
    get_batch_on_this_cp_rank,
    get_te_version,
    is_te_min_version,
    unwrap_model,
)
from megatron.training.argument_utils import gpt_config_from_args, pretrain_cfg_container_from_args
from megatron.training.arguments import core_transformer_config_from_args, parse_args, validate_args
from megatron.training.global_vars import (
    destroy_global_vars,
    get_args,
    get_run_config,
    initialize_runtime_services,
    set_args,
    set_run_config,
)
from megatron.training.training import get_model, setup_model_and_optimizer
from tests.unit_tests.test_utilities import Utils

if HAVE_TE:
    from megatron.core.extensions.transformer_engine import (
        TEColumnParallelGroupedLinear,
        TEColumnParallelLinear,
        TERowParallelGroupedLinear,
        TERowParallelLinear,
    )
else:
    TEColumnParallelGroupedLinear = None
    TEColumnParallelLinear = None
    TERowParallelGroupedLinear = None
    TERowParallelLinear = None

_SEED = 42


def _find_submodule(model, submodule_name):
    """
    Find sub-module in model
    """
    for name, submodule in model.named_modules():
        if name.endswith("." + submodule_name) or name == submodule_name:
            return submodule
    return None


def model_provider(
    pre_process=True,
    post_process=True,
    layer_spec_fn=get_gpt_layer_with_transformer_engine_spec,
    **config_kwargs,
):
    model_parallel_cuda_manual_seed(_SEED)
    args = get_args()
    cfg_container = get_run_config()

    config = core_transformer_config_from_args(args)
    use_te = args.transformer_impl == "transformer_engine"
    if use_te:
        layer_spec_fn = get_gpt_layer_with_transformer_engine_spec
    else:
        layer_spec_fn = get_gpt_layer_local_spec

    model = GPTModel(
        config=config,
        transformer_layer_spec=layer_spec_fn(
            args.num_experts, args.moe_grouped_gemm, args.qk_layernorm
        ),
        vocab_size=cfg_container.tokenizer.padded_vocab_size,
        max_sequence_length=args.max_position_embeddings,
        pre_process=pre_process,
        post_process=post_process,
        fp16_lm_cross_entropy=args.fp16_lm_cross_entropy,
        parallel_output=True,
        share_embeddings_and_output_weights=not args.untie_embeddings_and_output_weights,
        position_embedding_type=args.position_embedding_type,
        rotary_percent=args.rotary_percent,
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
    )
    return model


def create_test_args(tp, grouped_gemm, swiglu, squared_relu, use_te):
    destroy_global_vars()
    destroy_num_microbatches_calculator()

    sys.argv = ['test_upcycling.py']
    args = parse_args()
    args.num_layers = 2
    args.padded_vocab_size = 256
    args.hidden_size = 128
    args.num_attention_heads = 8
    args.max_position_embeddings = 256
    args.micro_batch_size = 1
    args.create_attention_mask_in_dataloader = True
    args.seq_length = 256
    args.tensor_model_parallel_size = tp
    if tp > 1:
        # During training, performance may degrade if MoE and tensor
        # parallelismare enabled without also enabling sequence parallelism.
        args.sequence_parallel = True
    args.context_parallel_size = 1
    args.num_experts = None
    args.train_iters = 1
    args.ckpt_format = 'torch_dist'
    args.moe_router_topk = 2
    args.moe_router_pre_softmax = False
    args.lr = 3e-5
    args.attention_dropout = 0.0
    args.hidden_dropout = 0.0
    args.no_save_optim = True
    args.no_load_optim = True
    args.no_load_rng = True
    args.moe_grouped_gemm = grouped_gemm
    args.transformer_impl = "transformer_engine" if use_te else "local"
    args.bf16 = True
    args.add_bias_linear = False
    args.moe_token_dispatcher_type = "alltoall"

    args.swiglu = swiglu
    args.squared_relu = squared_relu
    if args.squared_relu == True:
        assert args.swiglu == False, 'must set swiglu=False while squared_relu==True'
        args.bias_gelu_fusion = False
        args.bias_swiglu_fusion = False

    validate_args(args)
    set_args(args)
    # Temporary args/config duplication during the training-loop refactor:
    # migrated settings use config; remaining settings still use legacy args.
    cfg = pretrain_cfg_container_from_args(args)
    cfg.finalize()
    set_run_config(cfg)
    initialize_runtime_services(args, build_tokenizer=False, training=True)
    return args


def set_upcycling_args(ep, granularity, num_experts=8):
    args = get_args()
    args.moe_use_upcycling = True
    args.num_experts = num_experts
    args.expert_model_parallel_size = ep
    args.moe_upcycling_granularity = granularity
    dense_ffn_hidden_size = args.ffn_hidden_size
    args.ffn_hidden_size = dense_ffn_hidden_size // args.moe_upcycling_granularity
    args.moe_ffn_hidden_size = dense_ffn_hidden_size // args.moe_upcycling_granularity
    set_args(args)


def set_bias_value(dense_model):
    # change the bias value, make sure they are not zero
    state_dict = dense_model[0].state_dict()
    for name in state_dict:
        if name.endswith("bias"):
            value = state_dict[name]
            value = torch.randn(value.shape)
            state_dict[name] = value
    dense_model[0].load_state_dict(state_dict, strict=True)


class TestGPTModel:
    def setup_method(self, method):
        Utils.destroy_model_parallel()
        os.environ['CUDA_DEVICE_MAX_CONNECTIONS'] = '1'

    def teardown_method(self, method):
        Utils.destroy_model_parallel()
        destroy_global_vars()
        destroy_num_microbatches_calculator()

    @pytest.mark.parametrize(
        ('tp_ep', 'granularity', 'grouped_gemm', 'swiglu', 'squared_relu'),
        [pytest.param((1, 1), 1, False, False, False)],
    )
    def test_upcycling_Local(self, tp_ep, granularity, grouped_gemm, swiglu, squared_relu):
        tp = tp_ep[0]
        ep = tp_ep[1]
        args = create_test_args(tp, grouped_gemm, swiglu, squared_relu, use_te=False)

        torch.manual_seed(_SEED)
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=tp,
            virtual_pipeline_model_parallel_size=args.virtual_pipeline_model_parallel_size,
        )

        model_parallel_cuda_manual_seed(_SEED)
        cfg_container = Utils.pretrain_config_from_global_args(args, "gpt")
        cfg_container.model.transformer_layer_spec = get_gpt_layer_local_spec(
            args.num_experts, args.moe_grouped_gemm, args.qk_layernorm
        )
        pg_collection = ProcessGroupCollection.use_mpu_process_groups()
        dense_model, optimizer, opt_param_scheduler = setup_model_and_optimizer(
            ModelType.encoder_or_decoder,
            model_provider,
            cfg_container=cfg_container,
            pg_collection=pg_collection,
        )
        data = list(range(args.seq_length))
        input_ids = torch.tensor(data, dtype=torch.int64).repeat((args.micro_batch_size, 1)).cuda()
        position_ids = (
            torch.tensor(data, dtype=torch.int64).repeat((args.micro_batch_size, 1)).cuda()
        )
        attention_mask = torch.ones(
            (args.micro_batch_size, 1, args.seq_length, args.seq_length), dtype=bool
        ).cuda()
        dense_model = unwrap_model(dense_model)
        set_bias_value(dense_model)
        dense_logits = dense_model[0].forward(
            input_ids=input_ids, position_ids=position_ids, attention_mask=attention_mask
        )

        Utils.destroy_model_parallel()
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=tp, expert_model_parallel_size=ep
        )
        pg_collection = ProcessGroupCollection.use_mpu_process_groups()
        set_upcycling_args(ep, granularity, num_experts=2)
        # model_parallel_cuda_manual_seed(_SEED+1)
        model_cfg = gpt_config_from_args(args)
        model_cfg.transformer_layer_spec = get_gpt_layer_local_spec(
            args.num_experts, args.moe_grouped_gemm, args.qk_layernorm
        )
        builder_cls = model_cfg.get_builder_cls()
        builder = builder_cls(model_cfg)
        moe_model = builder.build_distributed_models(
            pg_collection=pg_collection,
            ddp_config=cfg_container.ddp,
            data_parallel_random_init=cfg_container.rng.data_parallel_random_init,
        )

        # Upcycle the dense model to the MoE model
        moe_model = unwrap_model(moe_model)

        state_dict = upcycling_utils.upcycle_state_dict(moe_model, dense_model)
        if len(moe_model) == 1:
            moe_model[0].load_state_dict(state_dict['model'], strict=True)
        else:
            for i in range(len(moe_model)):
                moe_model[i].load_state_dict(state_dict['model%d' % i], strict=True)

        moe_logits = moe_model[0].forward(
            input_ids=input_ids, position_ids=position_ids, attention_mask=attention_mask
        )
        # Compare the outputs of the MoE model and the dense model.
        assert torch.allclose(
            moe_logits, dense_logits, rtol=1e-01, atol=1e-01
        ), "The output of moe model do not match the output of dense model."

    @pytest.mark.parametrize(
        ('tp_ep', 'granularity', 'grouped_gemm', 'swiglu', 'squared_relu'),
        [pytest.param((1, 1), 1, False, False, False)],
    )
    def test_upcycling_multi_model_chunks(
        self, tp_ep, granularity, grouped_gemm, swiglu, squared_relu
    ):
        # Cover the virtual-pipeline path of ``upcycle_state_dict`` where ``moe_model``
        # and ``dense_model`` hold more than one model chunk. The single-chunk tests above
        # never exercise the ``len(moe_model) > 1`` branch.
        tp = tp_ep[0]
        ep = tp_ep[1]
        args = create_test_args(tp, grouped_gemm, swiglu, squared_relu, use_te=False)
        set_args(args)

        torch.manual_seed(_SEED)
        Utils.initialize_model_parallel(tensor_model_parallel_size=tp)

        dense_model, optimizer, opt_param_scheduler = setup_model_and_optimizer(
            ModelType.encoder_or_decoder, model_provider
        )
        dense_model = unwrap_model(dense_model)
        set_bias_value(dense_model)

        Utils.destroy_model_parallel()
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=tp, expert_model_parallel_size=ep
        )
        set_upcycling_args(ep, granularity, num_experts=2)
        moe_model = unwrap_model(get_model(model_provider, ModelType.encoder_or_decoder))

        # Emulate multiple model chunks by repeating the single chunk; this drives the
        # ``len(moe_model) > 1`` branch, which previously crashed with an ``AttributeError``
        # because the converter arguments were swapped and a state_dict was passed in place
        # of a module.
        moe_chunks = [moe_model[0], moe_model[0]]
        dense_chunks = [dense_model[0], dense_model[0]]
        state_dict = upcycling_utils.upcycle_state_dict(moe_chunks, dense_chunks)

        assert set(state_dict.keys()) == {'model0', 'model1'}
        # The multi-chunk branch must agree with the single-chunk branch for the same chunk.
        single = upcycling_utils.upcycle_state_dict([moe_model[0]], [dense_model[0]])
        for i in range(len(moe_chunks)):
            chunk = state_dict['model%d' % i]
            assert chunk.keys() == single['model'].keys()
            for k in chunk:
                # ``_extra_state`` entries are not tensors; the local linear layers return
                # ``None`` for them to stay compatible with the TE state dict.
                if k.endswith('_extra_state'):
                    continue
                assert torch.equal(chunk[k], single['model'][k]), f"Value mismatch for key {k}"
            moe_model[0].load_state_dict(chunk, strict=True)

    @pytest.mark.skipif(
        not HAVE_TE or not is_te_min_version("2.1.0"),
        reason="grouped_gemm requires TransformerEngine >= 2.1.0",
    )
    @pytest.mark.parametrize(
        ('tp_ep', 'granularity', 'grouped_gemm', 'swiglu', 'squared_relu'),
        [
            pytest.param((1, 2), 1, False, False, False),
            pytest.param((1, 2), 2, False, False, False),
            pytest.param((1, 2), 1, True, False, False),
            pytest.param((2, 1), 1, True, False, False),
            pytest.param((1, 2), 2, True, False, False),
            pytest.param((1, 2), 2, True, False, True),
            pytest.param((1, 2), 2, True, True, False),
        ],
    )
    def test_upcycling_TE(self, tp_ep, granularity, grouped_gemm, swiglu, squared_relu):
        tp = tp_ep[0]
        ep = tp_ep[1]
        args = create_test_args(tp, grouped_gemm, swiglu, squared_relu, use_te=True)
        set_args(args)

        torch.manual_seed(_SEED)
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=tp,
            virtual_pipeline_model_parallel_size=args.virtual_pipeline_model_parallel_size,
        )

        model_parallel_cuda_manual_seed(_SEED)
        cfg_container = Utils.pretrain_config_from_global_args(args, "gpt")
        cfg_container.model.transformer_layer_spec = get_gpt_layer_with_transformer_engine_spec(
            args.num_experts, args.moe_grouped_gemm, args.qk_layernorm
        )
        pg_collection = ProcessGroupCollection.use_mpu_process_groups()
        dense_model, optimizer, opt_param_scheduler = setup_model_and_optimizer(
            ModelType.encoder_or_decoder,
            model_provider,
            cfg_container=cfg_container,
            pg_collection=pg_collection,
        )
        data = list(range(args.seq_length))
        input_ids = torch.tensor(data, dtype=torch.int64).repeat((args.micro_batch_size, 1)).cuda()
        position_ids = (
            torch.tensor(data, dtype=torch.int64).repeat((args.micro_batch_size, 1)).cuda()
        )
        attention_mask = torch.ones(
            (args.micro_batch_size, 1, args.seq_length, args.seq_length), dtype=bool
        ).cuda()
        dense_model = unwrap_model(dense_model)
        set_bias_value(dense_model)
        dense_logits = dense_model[0].forward(
            input_ids=input_ids, position_ids=position_ids, attention_mask=attention_mask
        )

        Utils.destroy_model_parallel()
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=tp, expert_model_parallel_size=ep
        )
        pg_collection = ProcessGroupCollection.use_mpu_process_groups()
        set_upcycling_args(ep, granularity)
        # model_parallel_cuda_manual_seed(_SEED+1)
        model_cfg = gpt_config_from_args(args)
        model_cfg.transformer_layer_spec = get_gpt_layer_with_transformer_engine_spec(
            args.num_experts, args.moe_grouped_gemm, args.qk_layernorm
        )
        builder_cls = model_cfg.get_builder_cls()
        builder = builder_cls(model_cfg)
        moe_model = builder.build_distributed_models(
            pg_collection=pg_collection,
            ddp_config=cfg_container.ddp,
            data_parallel_random_init=cfg_container.rng.data_parallel_random_init,
        )

        # Upcycle the dense model to the MoE model
        moe_model = unwrap_model(moe_model)

        state_dict = upcycling_utils.upcycle_state_dict(moe_model, dense_model)
        if len(moe_model) == 1:
            moe_model[0].load_state_dict(state_dict['model'], strict=True)
        else:
            for i in range(len(moe_model)):
                mpu.set_virtual_pipeline_model_parallel_rank(i)
                moe_model[i].load_state_dict(state_dict['model%d' % i], strict=True)

        moe_logits = moe_model[0].forward(
            input_ids=input_ids, position_ids=position_ids, attention_mask=attention_mask
        )
        # Compare the outputs of the MoE model and the dense model.
        assert torch.allclose(
            moe_logits, dense_logits, rtol=1e-01, atol=1e-01
        ), "The output of moe model do not match the output of dense model."


class TestUpcyclingGLUAndBiases:
    """Tests for GLU splitting, Squared-ReGLU scaling, TEGroupedMLP biases, and router bias."""

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(_SEED)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @staticmethod
    def _build_dense_and_moe_layers(
        *,
        activation_func,
        gated_linear_unit: bool,
        add_bias_linear: bool,
        grouped_gemm: bool,
        granularity: int,
        num_experts: int = 4,
        moe_router_topk: int = 2,
        moe_router_pre_softmax: bool = False,
        hidden_size: int = 64,
        dense_ffn_hidden_size: int = 128,
    ):
        pg = ProcessGroupCollection.use_mpu_process_groups()
        moe_ffn_hidden_size = dense_ffn_hidden_size // granularity
        common = dict(
            num_layers=1,
            hidden_size=hidden_size,
            num_attention_heads=4,
            activation_func=activation_func,
            gated_linear_unit=gated_linear_unit,
            add_bias_linear=add_bias_linear,
            bias_activation_fusion=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            params_dtype=torch.float32,
        )
        dense_cfg = TransformerConfig(ffn_hidden_size=dense_ffn_hidden_size, **common)
        moe_cfg = TransformerConfig(
            ffn_hidden_size=moe_ffn_hidden_size,
            moe_ffn_hidden_size=moe_ffn_hidden_size,
            num_moe_experts=num_experts,
            moe_router_topk=moe_router_topk,
            moe_router_load_balancing_type="none",
            moe_router_pre_softmax=moe_router_pre_softmax,
            moe_token_dispatcher_type="alltoall",
            moe_grouped_gemm=grouped_gemm,
            **common,
        )
        fc1_cls = TEColumnParallelLinear if grouped_gemm else ColumnParallelLinear
        fc2_cls = TERowParallelLinear if grouped_gemm else RowParallelLinear
        dense_spec = ModuleSpec(
            module=MLP, submodules=MLPSubmodules(linear_fc1=fc1_cls, linear_fc2=fc2_cls)
        )
        if grouped_gemm:
            experts_spec = ModuleSpec(
                module=TEGroupedMLP,
                submodules=MLPSubmodules(
                    linear_fc1=TEColumnParallelGroupedLinear,
                    linear_fc2=TERowParallelGroupedLinear,
                ),
            )
        else:
            experts_spec = ModuleSpec(
                module=SequentialMLP,
                submodules=MLPSubmodules(linear_fc1=fc1_cls, linear_fc2=fc2_cls),
            )
        moe_spec = ModuleSpec(module=MoELayer, submodules=MoESubmodules(experts=experts_spec))
        sub_dense = TransformerLayerSubmodules(
            input_layernorm=IdentityOp,
            self_attention=IdentityOp,
            self_attn_bda=IdentityOp,
            pre_mlp_layernorm=IdentityOp,
            mlp=dense_spec,
            mlp_bda=IdentityOp,
        )
        sub_moe = TransformerLayerSubmodules(
            input_layernorm=IdentityOp,
            self_attention=IdentityOp,
            self_attn_bda=IdentityOp,
            pre_mlp_layernorm=IdentityOp,
            mlp=moe_spec,
            mlp_bda=IdentityOp,
        )
        dense_layer = TransformerLayer(dense_cfg, sub_dense, pg_collection=pg).cuda()
        moe_layer = TransformerLayer(moe_cfg, sub_moe, pg_collection=pg).cuda()

        torch.manual_seed(123)
        with torch.no_grad():
            for name, param in dense_layer.named_parameters():
                param.uniform_(-0.5, 0.5) if "bias" in name else param.normal_(0.0, 0.1)
        return dense_layer, moe_layer

    @pytest.mark.parametrize(
        ('activation_func', 'gated_linear_unit', 'grouped_gemm', 'granularity', 'max_rel_err'),
        [
            (F.silu, True, False, 2, 0.12),
            (F.gelu, True, False, 2, 0.12),
            (F.gelu, True, True, 2, 0.12),
            (squared_relu, True, False, 2, 1e-4),
            (squared_relu, True, True, 2, 2e-3),
            (F.gelu, False, True, 1, 2e-3),
        ],
    )
    def test_glu_variants_and_te_grouped_biases(
        self, activation_func, gated_linear_unit, grouped_gemm, granularity, max_rel_err
    ):
        if grouped_gemm and (not HAVE_TE or not is_te_min_version("2.1.0")):
            pytest.skip("grouped_gemm requires TransformerEngine >= 2.1.0")

        dense_layer, moe_layer = self._build_dense_and_moe_layers(
            activation_func=activation_func,
            gated_linear_unit=gated_linear_unit,
            add_bias_linear=True,
            grouped_gemm=grouped_gemm,
            granularity=granularity,
        )
        sd = upcycling_utils.upcycle_state_dict([moe_layer], [dense_layer])["model"]

        # Verify expert parameters have independent storage (no aliasing across expanded experts).
        if grouped_gemm:
            fc1_w_ptrs = [sd[f"mlp.experts.linear_fc1.weight{i}"].data_ptr() for i in range(4)]
            fc1_b_ptrs = [sd[f"mlp.experts.linear_fc1.bias{i}"].data_ptr() for i in range(4)]
            fc2_b_ptrs = [sd[f"mlp.experts.linear_fc2.bias{i}"].data_ptr() for i in range(4)]
        else:
            fc1_w_ptrs = [
                sd[f"mlp.experts.local_experts.{i}.linear_fc1.weight"].data_ptr() for i in range(4)
            ]
            fc1_b_ptrs = [
                sd[f"mlp.experts.local_experts.{i}.linear_fc1.bias"].data_ptr() for i in range(4)
            ]
            fc2_b_ptrs = [
                sd[f"mlp.experts.local_experts.{i}.linear_fc2.bias"].data_ptr() for i in range(4)
            ]
        assert len(set(fc1_w_ptrs)) == 4
        assert len(set(fc1_b_ptrs)) == 4
        assert len(set(fc2_b_ptrs)) == 4

        # Verify router.bias is 1D and replicated across granularity groups when granularity > 1.
        router_bias = sd["mlp.router.bias"]
        assert router_bias.shape == (4,)
        if granularity == 2:
            assert torch.equal(router_bias[0], router_bias[1])
            assert torch.equal(router_bias[2], router_bias[3])

        # Verify [gate_i; up_i] pairing for GLU variants (weights and biases).
        if gated_linear_unit and granularity == 2:
            dense_fc1_w = dense_layer.mlp.linear_fc1.weight.detach()
            dense_fc1_b = dense_layer.mlp.linear_fc1.bias.detach()
            scale = granularity ** (1 / 4 if activation_func == squared_relu else 1 / 3)
            gate_w, up_w = torch.chunk(dense_fc1_w * scale, 2, dim=0)
            gate_b, up_b = torch.chunk(dense_fc1_b * scale, 2, dim=0)
            e0_w_key = (
                "mlp.experts.linear_fc1.weight0"
                if grouped_gemm
                else "mlp.experts.local_experts.0.linear_fc1.weight"
            )
            e0_b_key = (
                "mlp.experts.linear_fc1.bias0"
                if grouped_gemm
                else "mlp.experts.local_experts.0.linear_fc1.bias"
            )
            expected_e0_w = torch.cat(
                [torch.tensor_split(gate_w, 2, dim=0)[0], torch.tensor_split(up_w, 2, dim=0)[0]],
                dim=0,
            )
            expected_e0_b = torch.cat(
                [torch.tensor_split(gate_b, 2, dim=0)[0], torch.tensor_split(up_b, 2, dim=0)[0]],
                dim=0,
            )
            assert torch.allclose(sd[e0_w_key], expected_e0_w, atol=1e-6, rtol=1e-6)
            assert torch.allclose(sd[e0_b_key], expected_e0_b, atol=1e-6, rtol=1e-6)

        moe_layer.load_state_dict(sd, strict=True)
        torch.manual_seed(999)
        x = torch.randn(16, 2, 64, device="cuda")
        with torch.no_grad():
            yd, bd = dense_layer._run_mlp(x, x, None, None)
            ym, bm = moe_layer._run_mlp(x, x, None, None)
            yd = yd + bd if bd is not None else yd
            ym = ym + bm if bm is not None else ym
        rel_l2_err = ((ym - yd).norm() / yd.norm()).item()
        assert rel_l2_err < max_rel_err, f"rel_l2_err={rel_l2_err} exceeded {max_rel_err}"

    def test_fc1_bias_size_one_and_fc2_bias_pre_softmax_scaling(self):
        dense_layer, moe_layer = self._build_dense_and_moe_layers(
            activation_func=F.gelu,
            gated_linear_unit=False,
            add_bias_linear=True,
            grouped_gemm=False,
            granularity=2,
            num_experts=4,
            moe_router_topk=2,
            moe_router_pre_softmax=True,
            hidden_size=16,
            dense_ffn_hidden_size=2,
        )
        sd = upcycling_utils.upcycle_state_dict([moe_layer], [dense_layer])["model"]

        # fc1 bias of size 1 per expert must stay 1D (1,), not collapse to 0D via squeeze(0).
        assert sd["mlp.experts.local_experts.0.linear_fc1.bias"].shape == (1,)

        # With pre_softmax=True, fc2.bias is scaled by (expansion_rate * granularity) / topk.
        # Here num_experts=4, granularity=2 -> expansion_rate=2, topk=2 -> scale = 4 / 2 = 2.0.
        expected_fc2_bias = dense_layer.mlp.linear_fc2.bias.detach() * 2.0
        assert torch.allclose(
            sd["mlp.experts.local_experts.0.linear_fc2.bias"],
            expected_fc2_bias,
            atol=1e-6,
            rtol=1e-6,
        )
        moe_layer.load_state_dict(sd, strict=True)
