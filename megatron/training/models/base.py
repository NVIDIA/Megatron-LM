# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import abc
import inspect
from dataclasses import dataclass, field
from dataclasses import fields as dataclass_fields
from typing import Any, Callable, ClassVar, Generic, Protocol, TypeVar, runtime_checkable

from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.enums import ModelType
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer import MegatronModule
from megatron.core.transformer.module import Float16Module


@runtime_checkable
class Serializable(Protocol):
    """Protocol for serializable configurations."""

    def as_dict(self) -> dict[str, Any]:
        """Serialize to dictionary with _target_ for class identification."""
        ...

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Serializable":
        """Deserialize from dictionary using _target_ to identify class."""
        ...


class TransformerSharedField:
    """A model-config field that the nested transformer config may declare too.

    The GPT and Hybrid model configs declare ``rotary_base`` and ``rotary_percent``, and so does
    Megatron Core's MLA transformer config, whose values MLA attention reads. While the nested
    config declares the field, it alone holds the value: the outer name reads and assigns the
    nested value, ``as_dict`` records it only in the nested entry, and ``None``, the constructor
    default, leaves it unchanged. Otherwise the outer config holds the value, and ``None`` selects
    ``default``.
    """

    def __init__(self, default: Any) -> None:
        self.default = default

    def __set_name__(self, owner: type, name: str) -> None:
        self.name = name
        # Not the field name, so copiers that reassign every instance attribute copy the stored
        # value as is instead of assigning it to a nested config that now holds its own.
        self.storage_name = f"_{name}_value"

    def nested_config(self, instance: Any) -> Any:
        """Return the nested transformer config if it declares this field, else ``None``."""
        transformer = instance.__dict__.get("transformer")
        if self.name in getattr(type(transformer), "__dataclass_fields__", {}):
            return transformer
        return None

    def __get__(self, instance: Any, owner: type | None = None) -> Any:
        if instance is None:
            # Class access supplies the dataclass default: the constructor was given no value.
            return None
        nested = self.nested_config(instance)
        if nested is not None:
            return getattr(nested, self.name)
        return instance.__dict__.get(self.storage_name, self.default)

    def __set__(self, instance: Any, value: Any) -> None:
        nested = self.nested_config(instance)
        if nested is None:
            instance.__dict__[self.storage_name] = self.default if value is None else value
        elif value is not None:
            setattr(nested, self.name, value)


def is_transformer_shared_field(config_cls: type, name: str) -> bool:
    """Whether ``name`` is a :class:`TransformerSharedField` of ``config_cls``."""
    return isinstance(inspect.getattr_static(config_cls, name, None), TransformerSharedField)


@dataclass
class ModelConfig:
    """Base class for model configurations.

    Each builder-backed model type (GPT, Hybrid, etc.) defines a concrete subclass with its
    own model-specific parameters. This class is a pure data container - all model
    construction logic lives in the corresponding ``ModelBuilder`` subclass.

    Builder-backed subclasses define:
        - ``builder``: a ``ClassVar[str]`` with the full import path to the
          associated ``ModelBuilder`` (e.g.
          ``'megatron.bridge.models.common.hybrid.HybridModelBuilder'``).

    Subclasses may also embed nested configs (e.g. ``TransformerConfig``) and
    proxy attribute access to them via ``__getattr__``/``__setattr__`` overrides.

    Serialization:
        Use ``as_dict()`` to serialize to a plain dict (includes a ``_target_`` key
        for class resolution and a ``_builder_`` key for builder resolution).
        Use ``from_dict()`` to reconstruct an instance from such a dict.

    Builder resolution:
        Call ``get_builder_cls()`` to dynamically import and return the builder
        class identified by the ``builder`` ClassVar.
    """

    # === Builder Metadata (Serializable) ===
    builder: ClassVar[str]
    """Class variable with full path to builder class (e.g.,
    'megatron.bridge.builders.GPTModelBuilder').
    """

    # === ModelOpt ===
    restore_modelopt_state: bool = False
    """Megatron-Bridge compatibility only: select the ModelOpt layer spec so Bridge can restore
    ModelOpt quantization/sparsity state itself. Megatron-LM never sets this; its GPT/Hybrid
    configs use ``transformations``. Remove together with its spec branches once Bridge no
    longer needs it."""

    extra_checkpoint_metadata: dict[str, Any] | None = None
    """Store for additional model-related metadata to save in the checkpoint. This 
    may be useful when extending Megatron-Core models, e.g. converting to/from HuggingFace.
    Must be serializable."""

    # === pre-wrap and post-wrap hooks ===
    pre_wrap_hooks: list[Callable[[list[MegatronModule]], list[MegatronModule]]] = field(default_factory=list)
    """List of functions that are executed before the model is wrapped with DDP/FSDP.
    Should take the model as the only argument and return a new model as the only return value.
    """

    post_wrap_hooks: list[Callable[[list[MegatronModule]], list[MegatronModule]]] = field(default_factory=list)
    """List of functions that are executed after model initialization is complete.
    Should take the model as the only argument and return a new model as the only return value.
    """

    def get_builder_cls(self) -> type:
        """Get the appropriate builder type for this config.
        Dynamically imports the builder from the string path.
        """
        from megatron.training.config.instantiate_utils import _resolve_target

        builder_cls = _resolve_target(self.builder, full_key="_builder_")
        if not isinstance(builder_cls, type) or not issubclass(builder_cls, ModelBuilder):
            raise TypeError(
                f"Builder target must resolve to a ModelBuilder class, got {self.builder!r}"
            )
        return builder_cls

    def as_dict(self) -> dict[str, Any]:
        """Serialize config to dictionary for saving.

        Includes:
        - _target_: Full class path for deserialization
        - _builder_: Full builder class path (serialized from ClassVar)
        - All dataclass fields, including nested dataclasses, except a
          :class:`TransformerSharedField` that the nested transformer config records
        """

        from megatron.training.config.utils import serialize_dataclass

        result = serialize_dataclass(
            self,
            skip_fields=frozenset({"pre_wrap_hooks", "post_wrap_hooks"}),
            encode_callables=True,
        )
        for config_field in dataclass_fields(self):
            descriptor = inspect.getattr_static(type(self), config_field.name, None)
            if (
                isinstance(descriptor, TransformerSharedField)
                and descriptor.nested_config(self) is not None
            ):
                # The nested config's entry records the value; keep one place to read and edit it.
                result.pop(config_field.name, None)
        result["_builder_"] = self.builder  # Serialize the builder path
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelConfig":
        """Deserialize config from dictionary.

        Uses _target_ to determine the correct class to instantiate.
        The builder is restored from the required _builder_ entry.

        Args:
            data: Dictionary with _target_ and config fields

        Returns:
            Instance of the appropriate ModelConfig subclass
        """

        def _from_dict(subdata, path):
            target = subdata.get("_target_")
            if target is None:
                raise ValueError("Cannot deserialize: missing '_target_' field")

            from megatron.training.config.instantiate_utils import (
                _resolve_target,
                validate_target_arguments,
            )

            config_cls = _resolve_target(target, full_key=path)

            # Filter to valid fields for this class
            valid_fields = {f.name for f in dataclass_fields(config_cls)}
            filtered_data = {k: v for k, v in subdata.items() if k in valid_fields and not k.startswith("_")}

            kwargs = {
                key: _from_value(value, f"{path}.{key}") for key, value in filtered_data.items()
            }
            validate_target_arguments(config_cls, (), kwargs, full_key=path)
            return config_cls(**kwargs)

        def _from_value(value, path):
            if isinstance(value, dict):
                if "_target_" in value:
                    from megatron.training.config.instantiate_utils import _resolve_target

                    _resolve_target(value["_target_"], full_key=path, check_callable=False)
                    if (
                        value.get("_call_", True) is False
                        or value.get("_partial_", False)
                        or "_args_" in value
                    ):
                        from megatron.training.config.instantiate_utils import instantiate

                        return instantiate(value)
                    return _from_dict(value, path)
                return {key: _from_value(item, f"{path}.{key}") for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return type(value)(
                    _from_value(item, f"{path}[{index}]") for index, item in enumerate(value)
                )
            return value

        result = _from_dict(data, "model")
        result.builder = data["_builder_"]

        return result


ModelT = TypeVar("ModelT", bound=MegatronModule)
BuildConfigT = TypeVar("BuildConfigT", bound=ModelConfig)


class ModelBuilder(abc.ABC, Generic[ModelT, BuildConfigT]):
    """Abstract base class for model builders.

    A builder takes a ``ModelConfig`` and produces distributed model instances -
    either a single pipeline stage via ``build_model()``, or a list of stages
    wrapped for distributed training via ``build_distributed_models()``.

    Each builder subclass should:
    1. Implement ``build_model()`` for the specific model type
    2. Implement ``build_distributed_models()`` to handle virtual pipeline parallelism,
       DDP/FSDP wrapping, and pre/post-wrap hook execution
    3. Be linked to its corresponding ``ModelConfig`` via the ``builder`` ClassVar

    Builders are factory objects, therefore any state saved in __init__ should not be modified
    and only used to build the model.

    Type Parameters:
        ModelT: The type of model this builder produces (e.g., MCoreGPTModel)
        BuildConfigT: The type of build config this builder accepts (e.g., GPTModelBuildConfig)
    """

    def __init__(self, model_config: ModelConfig):
        self._model_config = model_config

    @abc.abstractmethod
    def build_model(
        self,
        pg_collection: ProcessGroupCollection,
        pre_process: bool | None = None,
        post_process: bool | None = None,
        vp_stage: int | None = None,
    ) -> ModelT:
        """Build a model from the provided configurations.

        Args:
            pg_collection: Process groups for distributed training
            pre_process: Include embedding layer
            post_process: Include output layer
            vp_stage: Virtual pipeline stage

        Returns:
            The constructed model
        """
        ...

    @abc.abstractmethod
    def build_distributed_models(
        self,
        pg_collection: ProcessGroupCollection,
        ddp_config: DistributedDataParallelConfig | None = None,
        overlap_param_gather_with_optimizer_step: bool = False,
        use_megatron_fsdp: bool = False,
        use_torch_fsdp2: bool = False,
        wrap_with_ddp: bool = True,
        data_parallel_random_init: bool = False,
        mixed_precision_wrapper: Callable[[Any, MegatronModule], MegatronModule] | None = Float16Module,
        model_type: ModelType = ModelType.encoder_or_decoder,
        use_layer_wise_distributed_optimizer: bool = False,
        layer_wise_param_layout: str = "padded",
        device: Any | None = None,
    ) -> list[ModelT]:
        """Build model stages and wrap for distributed training.

        Args:
            pg_collection: Model communication process groups.
            ddp_config: DistributedDataParallel configuration
            overlap_param_gather_with_optimizer_step: Whether to overlap parameter gather with optimizer step
            use_megatron_fsdp: Whether to use Megatron FSDP
            use_torch_fsdp2: Whether to use Torch FSDP 2.0
            wrap_with_ddp: Set to False to skip DDP wrapper
            data_parallel_random_init: Whether to use data parallel random initialization
            mixed_precision_wrapper: Mixed precision wrapper, e.g. ``Float16Module``
            model_type: Deprecated flag, only used for backwards compatibility.
            use_layer_wise_distributed_optimizer: Whether the layerwise wiring runs.
            layer_wise_param_layout: See
                ``OptimizerConfig.layer_wise_param_layout``.
            device: Explicit model placement requested by the run configuration.

        Returns:
            List of model stages. If the model does not support virtual pipeline parallelism,
                this function should still return a single-item list.
        """
        ...


def compose_hooks(
    hooks: list[Callable[[list[MegatronModule]], list[MegatronModule]]],
) -> Callable[[list[MegatronModule]], list[MegatronModule]]:
    """Utility to compose pre/post-wrap hooks into a single function, preserving order.

    If `hooks` is empty, the returned function is an identity operation.

    Args:
        hooks: the list of hooks.

    Returns:
        A single function that executes all functions in `hooks`.
    """

    def composed_hook(model: list[MegatronModule]) -> list[MegatronModule]:
        for hook in hooks:
            model = hook(model)
        return model

    return composed_hook
