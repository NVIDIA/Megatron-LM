# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Typed construction of spec-selected diffusion transformers."""

from dataclasses import dataclass
from typing import Callable, ClassVar

from megatron.core.enums import ModelType
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.module import Float16Module
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.training.models.base import ModelBuilder, ModelConfig, compose_hooks


@dataclass(kw_only=True)
class DiTModelConfig(ModelConfig):
    """Architecture and execution capacity, serializable in native checkpoints."""

    builder: ClassVar[str] = "megatron.training.models.dit.DiTModelBuilder"
    transformer: TransformerConfig
    dit: object
    model_spec: ModuleSpec | Callable[["DiTModelConfig"], ModuleSpec]
    """Model components, or a factory called with this resolved config during construction."""
    seq_length: int
    share_embeddings_and_output_weights: bool = False
    position_embedding_type: str = "none"

    def __getattr__(self, name):
        try:
            transformer = object.__getattribute__(self, "transformer")
        except AttributeError:
            raise AttributeError(name) from None
        if hasattr(transformer, name):
            return getattr(transformer, name)
        raise AttributeError(name)

    def __setattr__(self, name, value):
        if name not in type(self).__dataclass_fields__:
            transformer = self.__dict__.get("transformer")
            if transformer is not None and hasattr(transformer, name):
                setattr(transformer, name, value)
                return
        super().__setattr__(name, value)

    def spec_metadata(self):
        """Resolve model/data policies without constructing model parameters."""
        metadata = getattr(self.model_spec, "metainfo", None)
        if not isinstance(metadata, dict):
            raise ValueError("DiT specifications must expose metainfo")
        return metadata

    def prepare_batch(self, samples, *, noise_config):
        """Delegate representation-specific packing to the selected specification."""
        factory = self.spec_metadata().get("prepare_batch")
        if not callable(factory):
            raise ValueError("DiT spec requires a prepare_batch callable")
        return factory(samples, self.dit, noise_config=noise_config)

    def estimate_flops(self, batch):
        """Count the selected architecture's actual logical batch work."""
        counter = self.spec_metadata().get("flops")
        if not callable(counter):
            raise ValueError("DiT spec requires a flops callable")
        return counter(self.transformer, self.dit, batch)

    def validate(self):
        """Check the DiT architecture, supported objectives and sequence capacity."""
        t = self.transformer
        self.dit.validate_transformer_config(t)
        if not isinstance(self.model_spec, ModuleSpec) and not callable(self.model_spec):
            raise TypeError("DiT model_spec must be a ModuleSpec or a callable returning one")
        if t.mtp_num_layers:
            raise ValueError("DiT does not support multi-token prediction")
        if t.calculate_per_token_loss:
            raise ValueError(
                "DiT normalizes video and audio separately; disable calculate_per_token_loss"
            )
        if self.seq_length <= 0:
            raise ValueError("DiT sequence capacity must be positive")

    def finalize(self):
        """Validate the DiT model contract before native model construction."""
        self.validate()


class DiTModelBuilder(ModelBuilder):
    """Use the ordinary Megatron precision, optimizer and FSDP lifecycle."""

    def build_model(self, pg_collection, pre_process=None, post_process=None, vp_stage=None):
        """Construct a complete DiT transformer after validating its configuration."""
        self._model_config.validate()
        model_spec = self._model_config.model_spec
        if not isinstance(model_spec, ModuleSpec) and callable(model_spec):
            model_spec = model_spec(self._model_config)
        if not isinstance(model_spec, ModuleSpec):
            raise TypeError("DiT model_spec factory must return ModuleSpec")
        config = self._model_config.transformer
        return build_module(
            model_spec,
            config=config,
            pg_collection=pg_collection,
            pre_process=True if pre_process is None else pre_process,
            post_process=True if post_process is None else post_process,
            vp_stage=vp_stage,
        )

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
        use_layer_wise_param_layout=True,
        device=None,
    ):
        """Apply native placement, precision and supported FSDP wrapping to DiT."""
        from megatron.training.models.dist_utils import unimodal_build_distributed_models

        if use_megatron_fsdp and ddp_config is None:
            raise ValueError("ddp_config is required for Megatron-FSDP")
        if use_torch_fsdp2 or (use_megatron_fsdp and ddp_config.megatron_fsdp_version != 2):
            raise ValueError("DiT FSDP training requires Megatron-FSDP v2")
        models = unimodal_build_distributed_models(
            self.build_model,
            self._model_config.transformer,
            pg_collection,
            ddp_config=ddp_config,
            overlap_param_gather_with_optimizer_step=overlap_param_gather_with_optimizer_step,
            use_megatron_fsdp=use_megatron_fsdp,
            use_torch_fsdp2=False,
            wrap_with_ddp=wrap_with_ddp,
            data_parallel_random_init=data_parallel_random_init,
            mixed_precision_wrapper=mixed_precision_wrapper,
            pre_wrap_hook=compose_hooks(self._model_config.pre_wrap_hooks),
            model_type=model_type,
            use_layer_wise_distributed_optimizer=use_layer_wise_distributed_optimizer,
            use_layer_wise_param_layout=use_layer_wise_param_layout,
            device=device,
        )
        updated = compose_hooks(self._model_config.post_wrap_hooks)(models)
        return models if updated is None else updated
