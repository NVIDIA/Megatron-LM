# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Distributed construction for Qwen4-Exp long-context SFT."""

from megatron.bridge.models.qwen.qwen4_exp_builder import Qwen4ExpVLModelBuilder
from megatron.core.enums import ModelType
from megatron.core.transformer.module import Float16Module
from megatron.core.utils import get_model_config
from megatron.training.models.base import compose_hooks
from megatron.training.models.dist_utils import unimodal_build_distributed_models

from .sft_fsdp import wrap_sft_model


class Qwen4ExpSFTBuilder(Qwen4ExpVLModelBuilder):
    """Use recorded MFSDPv2 prefetch order across the frozen vision and trainable decoder."""

    def build_distributed_models(
        self,
        pg_collection,
        ddp_config=None,
        overlap_param_gather_with_optimizer_step=False,
        use_megatron_fsdp=False,
        use_torch_fsdp2=False,
        wrap_with_ddp=True,
        data_parallel_random_init=False,
        mixed_precision_wrapper=Float16Module,
        model_type=ModelType.encoder_or_decoder,
        use_layer_wise_distributed_optimizer=False,
        layer_wise_param_layout="padded",
        device=None,
    ):
        config = self._model_config
        record_order = (
            wrap_with_ddp
            and use_megatron_fsdp
            and not use_torch_fsdp2
            and ddp_config is not None
            and ddp_config.megatron_fsdp_version == 2
        )
        chunks = unimodal_build_distributed_models(
            self.build_model,
            config.transformer,
            pg_collection,
            ddp_config=ddp_config,
            overlap_param_gather_with_optimizer_step=overlap_param_gather_with_optimizer_step,
            use_megatron_fsdp=use_megatron_fsdp,
            use_torch_fsdp2=use_torch_fsdp2,
            wrap_with_ddp=wrap_with_ddp and not record_order,
            data_parallel_random_init=data_parallel_random_init,
            mixed_precision_wrapper=mixed_precision_wrapper,
            pre_wrap_hook=compose_hooks(config.pre_wrap_hooks),
            model_type=model_type,
            use_layer_wise_distributed_optimizer=use_layer_wise_distributed_optimizer,
            layer_wise_param_layout=layer_wise_param_layout,
            device=device,
        )
        if record_order:
            ddp_config.resolve_bucket_size(
                num_parameters=sum(p.numel() for chunk in chunks for p in chunk.parameters()),
                data_parallel_size=pg_collection.dp_cp.size(),
            )
            chunks = [
                wrap_sft_model(chunk, get_model_config(chunk), ddp_config, pg_collection)
                for chunk in chunks
            ]
            if data_parallel_random_init:
                for chunk in chunks:
                    chunk.broadcast_params()
        wrapped = compose_hooks(config.post_wrap_hooks)(chunks)
        return chunks if wrapped is None else wrapped
