# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
import pytest
import torch

from megatron.core.optimizer import _get_megatron_fsdp_emerging_optimizer, get_megatron_optimizer
from megatron.core.optimizer.optimizer_config import OptimizerConfig, ParamKey, ParamPredicate


def test_layer_sharded_muon_tp_mode_requirements():
    """muon_tp_mode='layer_sharded' needs muon, the layer-wise path and no split-QKV."""
    ok = dict(optimizer='muon', use_layer_wise_distributed_optimizer=True, muon_split_qkv=False)
    OptimizerConfig(muon_tp_mode='layer_sharded', **ok).validate()
    # dist_muon is the deprecated alias for muon + the layer-wise path.
    OptimizerConfig(
        muon_tp_mode='layer_sharded', optimizer='dist_muon', muon_split_qkv=False
    ).validate()
    OptimizerConfig(
        muon_tp_mode='layer_sharded',
        optimizer='muon',
        use_distributed_optimizer=True,
        muon_split_qkv=False,
    ).validate()
    with pytest.raises(ValueError, match="requires optimizer='muon'"):
        OptimizerConfig(
            muon_tp_mode='layer_sharded', **{**ok, 'optimizer': 'adaptive_muon'}
        ).validate()
    with pytest.raises(ValueError, match="layer-wise"):
        OptimizerConfig(
            muon_tp_mode='layer_sharded', **{**ok, 'use_layer_wise_distributed_optimizer': False}
        ).validate()
    with pytest.raises(ValueError, match="split-QKV"):
        OptimizerConfig(muon_tp_mode='layer_sharded', **{**ok, 'muon_split_qkv': True}).validate()


def test_tensor_clip_granularity_requirements():
    """clip_grad_granularity='tensor' needs an emerging optimizer on the layer-wise path."""
    ok = dict(
        clip_grad_granularity='tensor', optimizer='muon', use_layer_wise_distributed_optimizer=True
    )
    OptimizerConfig(**ok).validate()
    for override, match in (
        ({'use_layer_wise_distributed_optimizer': False}, "layer-wise"),
        ({'optimizer': 'adam'}, "layer-wise"),
        ({'optimizer_cuda_graph': True}, "optimizer_cuda_graph"),
        ({'dsa_indexer_clip_grad': 1.0}, "dsa_indexer_clip_grad"),
        ({'clip_grad_tensor_ema_beta': 1.0}, "clip_grad_tensor_ema_beta"),
        ({'clip_grad_granularity': 'layer'}, "must be 'global' or 'tensor'"),
    ):
        with pytest.raises(ValueError, match=match):
            OptimizerConfig(**{**ok, **override}).validate()
    # MFSDP v2 builds Muon without the layer-wise optimizer, so without the clipper.
    with pytest.raises(NotImplementedError, match="clip_grad_granularity"):
        _get_megatron_fsdp_emerging_optimizer(
            OptimizerConfig(**ok, muon_split_qkv=False), [], {}, None, None
        )


@pytest.mark.parametrize("optimizer", ["adam", "adaptive_muon"])
def test_factory_rejects_invalid_optimizer_config(optimizer):
    """Standalone Core callers get validation without a training container."""
    config = OptimizerConfig(optimizer=optimizer, lr=1e-3, muon_tp_mode="layer_sharded")
    with pytest.raises(ValueError, match="requires optimizer='muon'"):
        get_megatron_optimizer(config, [])


def test_paramkey_matches():
    len_1_predicate = ParamPredicate(name="param_len_1", fn=lambda param: len(param.shape) == 1)
    endswith_bias = ParamKey(name="*.bias")
    has_dotbias = ParamKey(name="*.bias*")
    len_1_param = ParamKey(predicate=len_1_predicate)
    has_bias_or_len1_param = ParamKey(name="*.bias", predicate=len_1_predicate)
    has_attr = ParamKey(attr="is_embedding_or_output_parameter")

    assert endswith_bias.matches(torch.nn.Parameter(torch.empty(10, 10)), "interesting.bias")
    assert not endswith_bias.matches(
        torch.nn.Parameter(torch.empty(10, 10)), "something.bias.other"
    )
    assert has_dotbias.matches(torch.nn.Parameter(torch.empty(10)), "random.biasstuff")
    assert not has_dotbias.matches(torch.nn.Parameter(torch.empty(10, 10)), "random_bias_name")
    assert len_1_param.matches(torch.nn.Parameter(torch.empty(10)), "interesting.bias")
    assert not len_1_param.matches(torch.nn.Parameter(torch.empty(10, 10)), "interesting_bias")
    assert has_bias_or_len1_param.matches(
        torch.nn.Parameter(torch.empty(10, 10)), "interesting.bias"
    )
    assert has_bias_or_len1_param.matches(torch.nn.Parameter(torch.empty(10)), "interesting_bias")
    assert not has_bias_or_len1_param.matches(
        torch.nn.Parameter(torch.empty(10, 10)), "random_bias_name"
    )
    p_with_attr = torch.nn.Parameter(torch.empty(10, 10))
    setattr(p_with_attr, "is_embedding_or_output_parameter", True)
    assert has_attr.matches(p_with_attr, "interesting.bias")
    assert not has_attr.matches(torch.nn.Parameter(torch.empty(10, 10)), "interesting.bias")

    # We expect that if the return of the attribute is False, it should not match even if
    #  it has the attribute.
    setattr(p_with_attr, "is_embedding_or_output_parameter", False)
    assert not has_attr.matches(p_with_attr, "interesting.bias")
