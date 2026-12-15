# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
import copy
import logging
import os
from dataclasses import dataclass, field
from dataclasses import fields as dataclass_fields
from dataclasses import is_dataclass, replace
from typing import Any, Mapping, Type, TypeVar

from megatron.training.config.comm_overlap import CommOverlapConfig
from megatron.training.config.mixed_precision import MixedPrecisionConfig, get_mixed_precision_config
import torch

try:
    import yaml

    HAVE_YAML = True
except ImportError:
    HAVE_YAML = False

from megatron.core._rank_utils import safe_get_world_size
from megatron.core.context_parallel.module import validate_idm_cp_boundary
from megatron.core.distributed.distributed_data_parallel_config import DistributedDataParallelConfig
from megatron.core.distributed.torch_fully_sharded_data_parallel_config import (
    TorchFullyShardedDataParallelConfig,
)
from megatron.core.inference.shards_spec import spec_declares_disaggregation
from megatron.core.msc_utils import maybe_msc
from megatron.core.num_microbatches_calculator import (
    StepBatchsizeNumMicroBatchesCalculator,
    get_current_global_batch_size,
    update_num_microbatches,
)
from megatron.core.optimizer import OptimizerConfig
from megatron.core.rerun_state_machine import RerunStateMachine
from megatron.core.tensor_parallel.gtp_parallel_layout import GTPParallelLayout
from megatron.core.utils import is_te_min_version, is_torch_min_version
from megatron.training.config.common_config import DistributedInitConfig, ProfilingConfig, RNGConfig
from megatron.training.config.dataset_config import (
    DataConfig,
    dataset_family_from_type,
    resolve_dataset_class,
)
from megatron.training.config.inference_config import InferenceSetupConfig
from megatron.training.config.instantiate_utils import InstantiationMode, instantiate
from megatron.training.config.offline_distillation_config import OfflineDistillationConfig
from megatron.training.config.resilience_config import (
    FaultToleranceConfig,
    RerunStateMachineConfig,
    StragglerDetectionConfig,
)
from megatron.training.config.rl_config import RLConfig
from megatron.training.config.training_config import (
    CheckpointConfig,
    LoggerConfig,
    SchedulerConfig,
    TokenizerConfig,
    TrainingConfig,
    ValidationConfig,
)
from megatron.training.config.utils import (
    _resolve_target_class,
    sanitize_dataclass_config,
    serialize_dataclass,
    serialize_value,
)
from megatron.training.config.yaml_utils import safe_yaml_representers
from megatron.training.datasets.sft_dataset import SFTDatasetConfig
from megatron.training.datasets.utils import get_training_data_sequence_length
from megatron.training.models import (
    BertModelConfig,
    LLaVAModelConfig,
    MimoBuildConfig,
    T5ModelConfig,
)
from megatron.training.models.base import ModelConfig
from megatron.training.models.distillation import DistillationConfig, validate_distillation_student

T = TypeVar("T", bound="ConfigContainerBase")
logger = logging.getLogger(__name__)

_FROZEN_OPTIMIZER_FLAGS = (
    "use_distributed_optimizer",
    "overlap_param_gather",
    "overlap_param_gather_with_optimizer_step",
)


@dataclass(kw_only=True)
class ConfigContainerBase:
    """
    Configuration container base class for Megatron configurations.

    Provides validation, runtime finalization, and YAML/Dict serialization.
    """

    _finalized: bool = field(default=False, init=False, repr=False, compare=False)

    def validate(self) -> None:
        """Check sub-configs without mutation; callers may validate repeatedly."""
        for config_field in dataclass_fields(self):
            config = getattr(self, config_field.name)
            validate = getattr(config, "validate", None)
            if callable(validate):
                validate()

    def finalize(self) -> None:
        """Validate and apply runtime derivations once, before runtime initialization.

        Called by ``initialize_megatron``, not by configuration-editing code.
        Re-entering initialization (e.g. an in-process restart) does not apply the
        derivations again. After finalization, treat layout and RNG policy as fixed;
        create a new container for a differently configured run. The lifecycle flag
        is private and is not saved in YAML/checkpoint configuration metadata.
        """
        if self._finalized:
            return
        self.validate()
        self._finalize()
        self._finalized = True

    def _finalize(self) -> None:
        """Apply shared runtime derivations after all validation has succeeded."""
        rng = getattr(self, "rng", None)
        if rng is not None:
            rng.finalize_model_config(getattr(self, "model", None))
        finalize_model = getattr(getattr(self, "model", None), "finalize", None)
        if callable(finalize_model):
            finalize_model()

    @classmethod
    def from_dict(
        cls: Type[T],
        config_dict: dict[str, Any],
        mode: InstantiationMode = InstantiationMode.STRICT,
    ) -> T:
        """
        Create a config container from a dictionary.

        Args:
            config_dict: Dictionary containing configuration
            mode: Serialization mode (strict or lenient)

        Returns:
            A new instance of this class initialized with the dictionary values
        """
        # Make a copy to avoid modifying the input
        config_dict = copy.deepcopy(config_dict)

        assert "_target_" in config_dict

        # Name the document's own container before the key checks below hide the mismatch.
        target = config_dict["_target_"]
        target_cls = _resolve_target_class(target) if isinstance(target, str) else None
        if isinstance(target_cls, type) and not issubclass(target_cls, cls):
            name = target_cls.__qualname__
            raise TypeError(
                f"Expected {cls.__qualname__}, got {name}; load this document with "
                f"{name}.from_dict or {name}.from_yaml."
            )

        # Apply backward compatibility: remove init=False fields that may have been
        # serialized by older versions (these are computed in __post_init__)
        config_dict = sanitize_dataclass_config(config_dict)

        # Check for extra keys in strict mode
        expected_fields = {f.name for f in dataclass_fields(cls) if not f.name.startswith("_")}
        expected_fields.add("_target_")  # Add _target_ as a valid field
        extra_keys = set(config_dict.keys()) - expected_fields

        if extra_keys:
            if mode == InstantiationMode.STRICT:
                raise ValueError(f"Dictionary contains extra keys not in {cls.__qualname__}: {extra_keys}")
            else:
                # In lenient mode, remove extra keys
                for key in extra_keys:
                    config_dict.pop(key)

        # Use instantiate to create the object
        instance = instantiate(config_dict, mode=mode)
        if not isinstance(instance, cls):
            name = type(instance).__qualname__
            raise TypeError(
                f"Expected {cls.__qualname__}, got {name}; load this document with "
                f"{name}.from_dict or {name}.from_yaml."
            )
        return instance

    @classmethod
    def from_yaml(cls: Type[T], yaml_path: str, mode: InstantiationMode = InstantiationMode.LENIENT) -> T:
        """
        Create a config container from a YAML file.

        Args:
            yaml_path: Path to the YAML file
            mode: Serialization mode (strict or lenient)

        Returns:
            A new instance of this class initialized with the YAML file values
        """
        if not HAVE_YAML:
            raise ImportError(
                "PyYAML is required to load a config from YAML. "
                "Install via `pip install pyyaml`."
            )

        from omegaconf import OmegaConf

        yaml_path_exists = maybe_msc.os.path.exists(yaml_path)

        if not yaml_path_exists:
            raise FileNotFoundError(f"YAML file not found: {yaml_path}")

        with maybe_msc.open(yaml_path, "r") as f:
            config_dict = yaml.safe_load(f)

        # Convert to OmegaConf first for better compatibility with instantiate
        conf = OmegaConf.create(config_dict)

        return cls.from_dict(OmegaConf.to_container(conf, resolve=True), mode=mode)

    def to_dict(self, **section_overrides: Mapping[str, Any]) -> dict[str, Any]:
        """
        Convert the config container to a dictionary.

        Also converts any nested dataclasses (both ConfigContainer and regular dataclasses)
        to dictionaries recursively.

        ``section_overrides`` map a section name to the fields whose values the result carries
        in place of the section's (a checkpoint save records its own directory and format this
        way). A shallow overlay of the section's own fields: the values are converted like the
        rest, the section's ``_target_`` is kept, and neither the live config nor the mappings
        are written. Unknown sections or fields and non-mapping overrides are rejected.

        Returns:
            Dictionary representation of this config
        """
        sections = {f.name for f in dataclass_fields(self) if not f.name.startswith("_")}
        unknown = set(section_overrides) - sections
        if unknown:
            raise ValueError(
                f"{self.__class__.__qualname__} has no section named {sorted(unknown)}"
            )
        result = serialize_dataclass(self)
        for name, overrides in section_overrides.items():
            result[name] = self._overlay_section(name, getattr(self, name), overrides)
        return result

    @classmethod
    def _overlay_section(cls, name: str, section: Any, overrides: Mapping[str, Any]) -> dict:
        """The serialized ``section`` with ``overrides`` (field name to value) in place of its
        own values."""
        if not isinstance(overrides, Mapping):
            raise TypeError(
                f"overrides of section {name!r} must map field names to values, "
                f"got {type(overrides).__name__}"
            )
        if not (is_dataclass(section) and not isinstance(section, type)):
            raise TypeError(f"section {name!r} is not a dataclass; it takes no overrides")
        unknown = set(overrides) - {item.name for item in dataclass_fields(section)}
        if unknown:
            raise ValueError(f"section {name!r} has no field named {sorted(unknown)}")
        serialized = serialize_value(section)
        return {
            **serialized,
            **{field: serialize_value(value) for field, value in overrides.items()},
        }

    def to_yaml(self, yaml_path: str, **section_overrides: Mapping[str, Any]) -> None:
        """
        Save the config container to a YAML file.

        Args:
            yaml_path: Path where to save the YAML file.
            section_overrides: Passed to ``to_dict``: fields of the named sections whose values
                the file carries in place of the section's.
        """
        if not HAVE_YAML:
            raise ImportError(
                "PyYAML is required to save a config to YAML. "
                "Install via `pip install pyyaml`."
            )

        config_dict = self.to_dict(**section_overrides)

        with safe_yaml_representers():
            with maybe_msc.open(yaml_path, "w") as f:
                yaml.safe_dump(config_dict, f, default_flow_style=False)

    def print_yaml(self) -> None:
        """
        Print the config container to the console in YAML format.
        """
        if not HAVE_YAML:
            raise ImportError(
                "PyYAML is required to print a config as YAML. "
                "Install via `pip install pyyaml`."
            )

        config_dict = self.to_dict()
        with safe_yaml_representers():
            print(yaml.safe_dump(config_dict, default_flow_style=False))

    def __deepcopy__(self, memo):
        """Support for deep copying."""
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result

        for f in dataclass_fields(self):
            setattr(result, f.name, copy.deepcopy(getattr(self, f.name), memo))

        return result


@dataclass(kw_only=True)
class PretrainConfigContainer(ConfigContainerBase):
    """Training configuration; requires a model with a non-null transformer config."""

    train: TrainingConfig
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    model: ModelConfig | BertModelConfig | T5ModelConfig | LLaVAModelConfig | MimoBuildConfig
    optimizer: OptimizerConfig
    scheduler: SchedulerConfig
    data: DataConfig = field(default_factory=DataConfig)
    """The dataset config, the loader settings and the dataset class. The GPT entry points build
    their datasets from it (``gpt_data_config_from_args``); every other entry point carries the
    loader settings only (``data.dataset is None``). See ``megatron.training.config.dataset_config``."""
    ddp: DistributedDataParallelConfig = field(default_factory=DistributedDataParallelConfig)
    dist: DistributedInitConfig = field(default_factory=DistributedInitConfig)
    rng: RNGConfig = field(default_factory=RNGConfig)
    logger: LoggerConfig
    checkpoint: CheckpointConfig
    profiling: ProfilingConfig = field(default_factory=ProfilingConfig)
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)

    rerun_state_machine: RerunStateMachineConfig = field(default_factory=RerunStateMachineConfig)
    straggler: StragglerDetectionConfig | None = None
    fault_tolerance: FaultToleranceConfig = field(default_factory=FaultToleranceConfig)

    mixed_precision: MixedPrecisionConfig | str | None = None
    """Convenience config coordinating model, optimizer, and DDP precision, or a registered recipe name."""

    comm_overlap: CommOverlapConfig | None = None
    """Convenience config coordinating communication overlap across model, optimizer, and DDP configs."""

    forward_step: str | None = None
    """The forward step to train with, as a ``module:function`` reference; recipes set it.

    The recipe runner, ``run_recipe.py``, loads it through the config target allowlist, which
    allows ``megatron.training.`` targets by default.
    """

    @staticmethod
    def upgrade_cfg_dict(section: dict) -> dict:
        """Backwards compat for algorithm dict (`rl`, `distillation`, `offline_distillation`)."""
        retired = ("rl", "distillation", "offline_distillation")
        return {key: value for key, value in section.items() if key not in retired}

    def get_model_world_size(self) -> int:
        """Return ranks in the model grid, which may be a subset of the launch."""
        launch_world_size = safe_get_world_size()
        world_size = (
            self.model.mimo_llm_world_size if isinstance(self.model, MimoBuildConfig) else None
        )
        if world_size is None:
            world_size = launch_world_size
        if not 0 < world_size <= launch_world_size:
            raise ValueError("Training model world size must fit within the global launch")
        return world_size

    def get_parallel_layout(self, model_world_size: int) -> GTPParallelLayout:
        """Build the model's parallel layout without discovering the launch environment.

        ``model_world_size`` is the number of ranks assigned to this model, not
        necessarily the global launch size. Runtime callers resolve it through
        ``get_model_world_size()``; callers inspecting a hypothetical layout may
        supply it directly. Transformer CP already includes GTP sequence shards,
        whereas the layout's CP excludes them.
        """
        transformer = self.model.transformer
        tp = transformer.tensor_model_parallel_size
        pp = transformer.pipeline_model_parallel_size
        cp = transformer.context_parallel_size
        weight_size = transformer.gtp_weight_remat_size
        if min(tp, pp, cp, weight_size) < 1:
            raise ValueError("Parallel sizes must be positive")
        sequence_shards = transformer.gtp_remat_num_sequence_shards
        if cp % sequence_shards:
            raise ValueError("Runtime context-parallel size must contain the GTP sequence shards")
        return GTPParallelLayout(
            world_size=model_world_size,
            tp=tp,
            pp=pp,
            cp=cp // sequence_shards,
            weight_size=weight_size,
            num_sequence_shards=sequence_shards,
        )

    def get_data_parallel_size(self) -> int:
        """Return replica DP, excluding batch partitions within GTP weight groups."""
        return self.get_parallel_layout(self.get_model_world_size()).dp

    def get_batch_parallel_size(self) -> int:
        """Return independent batch partitions, including GTP batch shards but not CP."""
        return self.get_parallel_layout(self.get_model_world_size()).batch_parallel_size

    def _optimizer_with_model_precision(self) -> OptimizerConfig:
        """Return an optimizer copy with authoritative model precision, without mutation."""
        precision = {
            name: getattr(self.model.transformer, name)
            for name in ("fp16", "bf16", "params_dtype", "fp8_recipe")
        }
        # An inactive model recipe must not select the optimizer's quantized path.
        if not self.model.transformer.fp8 and not self.model.transformer.fp4:
            precision["fp8_recipe"] = None
        return replace(self.optimizer, **precision)

    def _resolve_batch_sizes(
        self, batch_parallel_size: int | None = None
    ) -> tuple[int | None, int | None, int | None]:
        """Check effective train/eval batch sizes without mutating configuration."""
        micro_batch_size = self.train.micro_batch_size
        if batch_parallel_size is not None:
            assert batch_parallel_size > 0
            assert micro_batch_size is not None, "Training requires a micro batch size"
        if micro_batch_size is not None:
            assert micro_batch_size > 0, "Training micro batch size must be positive"
        global_batch_size = self.train.global_batch_size
        if global_batch_size is None and batch_parallel_size is not None:
            global_batch_size = micro_batch_size * batch_parallel_size
        if global_batch_size is not None:
            assert global_batch_size > 0, "Training global batch size must be positive"
        batch_multiple = micro_batch_size
        if batch_multiple is not None and batch_parallel_size is not None:
            batch_multiple *= batch_parallel_size
        # Reduction mode and schedules validate the effective/current batch in the
        # calculator; a schedule may resume after entries for a different topology.
        if (
            not self.train.decrease_batch_size_if_needed
            and self.train.step_batch_size_schedule is None
            and global_batch_size is not None
            and batch_multiple is not None
        ):
            assert global_batch_size % batch_multiple == 0, (
                "Training global batch size must be divisible by its microbatch size "
                "times batch parallel size"
            )
        eval_global_batch_size = self.validation.eval_global_batch_size
        if eval_global_batch_size is None:
            eval_global_batch_size = global_batch_size
        eval_micro_batch_size = self.validation.eval_micro_batch_size
        if eval_micro_batch_size is None:
            eval_micro_batch_size = micro_batch_size
        if eval_micro_batch_size is not None:
            assert eval_micro_batch_size > 0, "Evaluation micro batch size must be positive"
        if eval_global_batch_size is not None:
            assert eval_global_batch_size > 0, "Evaluation global batch size must be positive"
        eval_batch_multiple = eval_micro_batch_size
        if eval_batch_multiple is not None and batch_parallel_size is not None:
            eval_batch_multiple *= batch_parallel_size
        if eval_global_batch_size is not None and eval_batch_multiple is not None:
            assert eval_global_batch_size % eval_batch_multiple == 0, (
                "Evaluation global batch size must be divisible by its microbatch size "
                "times batch parallel size"
            )
        return global_batch_size, eval_global_batch_size, eval_micro_batch_size

    def _resolve_scheduler_step_fields(self):
        """Calculate user-unspecified scheduler configuration arguments from configurable fields."""

        # Without a training horizon there is nothing to resolve; building the optimizer param
        # scheduler (get_optimizer_param_scheduler) is what requires one.
        if self.train.train_iters is None and self.train.train_samples is None:
            return
        # Iteration-based training.
        if self.train.train_iters:
            horizon = self.scheduler.max_steps
            if horizon is not None:
                self.scheduler.lr_decay_iters = horizon
            elif self.scheduler.lr_decay_iters is None:
                self.scheduler.lr_decay_iters = self.train.train_iters
            if self.scheduler.lr_decay_style == "WSD" and self.scheduler.lr_wsd_decay_iters is None:
                self.scheduler.lr_wsd_decay_iters = self.scheduler.lr_decay_iters
            if self.train.step_batch_size_schedule is not None:
                # Each step advances the scheduler by the scheduled global batch size, so convert
                # iteration counts into the samples the schedule consumes over those iterations.
                # finalize() runs before the global calculator exists, so walk a private one.
                calculator = _build_step_batch_size_calculator(self)
                self.scheduler.lr_decay_steps = _get_samples_for_iterations(
                    calculator, self.scheduler.lr_decay_iters
                )
                self.scheduler.wd_incr_steps = _get_samples_for_iterations(
                    calculator, self.train.train_iters if horizon is None else horizon
                )
                self.scheduler.wsd_decay_steps = None
                if self.scheduler.lr_wsd_decay_iters is not None:
                    # The WSD anneal covers the last lr_wsd_decay_iters iterations of the decay.
                    anneal_start_samples = _get_samples_for_iterations(
                        calculator,
                        self.scheduler.lr_decay_iters - self.scheduler.lr_wsd_decay_iters,
                    )
                    self.scheduler.wsd_decay_steps = (
                        self.scheduler.lr_decay_steps - anneal_start_samples
                    )
                if self.scheduler.lr_warmup_fraction is not None:
                    lr_warmup_iters = (
                        self.scheduler.lr_warmup_fraction * self.scheduler.lr_decay_iters
                    )
                else:
                    lr_warmup_iters = self.scheduler.lr_warmup_iters
                self.scheduler.lr_warmup_steps = _get_samples_for_iterations(
                    calculator, lr_warmup_iters
                )
                return
            self.scheduler.lr_decay_steps = self.scheduler.lr_decay_iters * self.train.global_batch_size
            self.scheduler.wd_incr_steps = (
                self.train.train_iters if horizon is None else horizon
            ) * self.train.global_batch_size
            self.scheduler.wsd_decay_steps = None
            if self.scheduler.lr_wsd_decay_iters is not None:
                self.scheduler.wsd_decay_steps = self.scheduler.lr_wsd_decay_iters * self.train.global_batch_size
            if self.scheduler.lr_warmup_fraction is not None:
                self.scheduler.lr_warmup_steps = self.scheduler.lr_warmup_fraction * self.scheduler.lr_decay_steps
            else:
                self.scheduler.lr_warmup_steps = self.scheduler.lr_warmup_iters * self.train.global_batch_size
        # Sample-based training.
        elif self.train.train_samples:
            # We need to set training iters for later use. Technically
            # we need to adjust the training samples too (due to last
            # batch being incomplete) but we leave it as is for now.
            update_train_iters(self.train, seq_length=get_training_data_sequence_length(self))
            if self.scheduler.lr_decay_samples is None:
                self.scheduler.lr_decay_samples = self.train.train_samples
            self.scheduler.lr_decay_steps = self.scheduler.lr_decay_samples
            self.scheduler.wd_incr_steps = self.train.train_samples
            self.scheduler.wsd_decay_steps = self.scheduler.lr_wsd_decay_samples
            if self.scheduler.lr_warmup_fraction is not None:
                self.scheduler.lr_warmup_steps = self.scheduler.lr_warmup_fraction * self.scheduler.lr_decay_steps
            else:
                self.scheduler.lr_warmup_steps = self.scheduler.lr_warmup_samples

    def validate(self) -> None:
        """Validate each section and the cross-config GTP and batch-size policies."""
        # On its own, a training container builds no optimizer only under skip_train.
        self._validate(builds_optimizer=not self.validation.skip_train)

    def _validate(self, *, builds_optimizer: bool) -> "PretrainConfigContainer":
        """`validate()`, told whether the run builds an optimizer: a root container knows of
        algorithm sections that build none (`RootConfigContainer.builds_optimizer`).

        Returns the container the rules ran on: a modified copy of this one."""
        if self.model is None:
            raise ValueError("Training requires a model config")
        if getattr(self.model, "transformer", None) is None:
            raise ValueError("Training requires model.transformer to be configured")

        effective = self
        transformer = self.model.transformer
        finalize_model = not self._finalized and callable(getattr(transformer, "finalize", None))
        if self.mixed_precision is not None or self.comm_overlap is not None or finalize_model:
            # Copy the outer dataclass explicitly: attribute forwarding can delegate
            # __deepcopy__ to the transformer and return the wrong config type.
            effective = replace(
                self,
                model=replace(self.model, transformer=copy.deepcopy(transformer)),
                optimizer=copy.deepcopy(self.optimizer),
                ddp=copy.deepcopy(self.ddp),
                rng=replace(self.rng),
            )

        # Apply convenience overrides before resolving deferred model settings.
        if self.mixed_precision is not None:
            effective_mp = copy.copy(get_mixed_precision_config(self.mixed_precision))
            effective_mp.validate()
            effective_mp.setup(effective.model, effective.optimizer, effective.ddp)
        if self.comm_overlap is not None:
            effective_comm = copy.deepcopy(self.comm_overlap)
            effective_comm.finalize()
            effective_comm.setup(effective.model, effective.optimizer, effective.ddp)

        if finalize_model:
            # Core post-init also sets this process-wide precision flag. Validation
            # must leave it alone, including when a config check raises.
            matmul = torch.backends.cuda.matmul
            allow_bf16_reduction = matmul.allow_bf16_reduced_precision_reduction
            try:
                ConfigContainerBase._finalize(effective)
            finally:
                matmul.allow_bf16_reduced_precision_reduction = allow_bf16_reduction
        effective_optim = effective._optimizer_with_model_precision()
        if self.train.freeze_all_layers:
            # Resolve aliases on the private copy first: Muon derives its layer-wise path
            # from use_distributed_optimizer, which the frozen policy then disables.
            effective_optim.finalize_optimizer_config()
            effective_optim = replace(effective_optim, **dict.fromkeys(_FROZEN_OPTIMIZER_FLAGS, False))
        # Every optimizer check sees the policy that will run; the live config stays unchanged.
        effective = replace(effective, optimizer=effective_optim)
        if not builds_optimizer:
            # No optimizer, no optimizer state to load: the load policy finalization derives.
            effective.checkpoint = replace(self.checkpoint, load_optim=False)
        ConfigContainerBase.validate(effective)
        # Config-only topology checks also run when validating a recipe off-cluster.
        # Launch world-size checks remain in the runtime parallel-size helpers.
        transformer = effective.model.transformer
        validate_idm_cp_boundary(
            transformer,
            ordinary_idm=effective.data.use_per_sequence_balancing(),
            micro_batch_size=effective.train.micro_batch_size,
        )
        if (
            transformer.max_seq_length_per_sample is not None
            and transformer.max_seq_length_per_sample <= 0
        ):
            raise ValueError("model.transformer.max_seq_length_per_sample must be positive")
        tp = transformer.tensor_model_parallel_size
        pp = transformer.pipeline_model_parallel_size
        cp = transformer.context_parallel_size
        weight_size = transformer.gtp_weight_remat_size
        if min(tp, pp, cp, weight_size) < 1:
            raise ValueError("Parallel sizes must be positive")
        sequence_shards = transformer.gtp_remat_num_sequence_shards
        if cp % sequence_shards:
            raise ValueError("Runtime context-parallel size must contain the GTP sequence shards")
        if isinstance(self.model, MimoBuildConfig) and self.model.mimo_llm_world_size is not None:
            world_size = self.model.mimo_llm_world_size
            if world_size <= 0:
                raise ValueError("MIMO language-model world size must be positive")
            if world_size % (tp * pp * (cp // sequence_shards) * weight_size):
                raise ValueError(
                    "MIMO language-model world size must be divisible by its model parallel size"
                )
        if sequence_shards > 1:
            if self.checkpoint.ckpt_format != "torch_dist":
                raise ValueError("GTP sequence sharding requires torch_dist checkpoints")
            if isinstance(self.ddp, TorchFullyShardedDataParallelConfig) or self.ddp.use_megatron_fsdp:
                raise ValueError("GTP sequence sharding uses Megatron DDP, not FSDP")
            if self.dist.use_tp_pp_dp_mapping:
                raise ValueError("GTP sequence sharding does not support TP-PP-DP mapping")
        effective._validate_checkpoint()
        if self.fault_tolerance.enable_ft_package and not self.checkpoint.save:
            raise ValueError("checkpointing save dir must be set to enable fault tolerance")
        if self.train.freeze_all_layers and transformer.freeze_base_model_for_mtp:
            raise ValueError("freeze_all_layers cannot be combined with freeze_base_model_for_mtp.")
        effective._resolve_batch_sizes()
        effective._validate_ddp_config()
        effective_optim.validate_run(
            ddp_config=effective.ddp,
            use_torch_fsdp2=isinstance(self.ddp, TorchFullyShardedDataParallelConfig),
            ckpt_format=self.checkpoint.ckpt_format,
        )
        # A conversion run saves its optimizer under --ckpt-convert-format, which the check above
        # does not see. A skip_train run builds no optimizer, and --no-save-optim skips its state.
        if (
            self.checkpoint.ckpt_convert_format == "torch"
            and self.checkpoint.save_optim
            and not self.validation.skip_train
            and effective_optim.uses_layer_wise_distributed_optimizer()
        ):
            raise ValueError(
                "--ckpt-convert-format torch does not save the state of the DistributedOptimizer "
                "that the LayerWise layouts chain next to the layer-wise optimizer. Use "
                "--ckpt-convert-format torch_dist, or --no-save-optim to convert the model only."
            )
        effective_optim.validate_model(
            moe_single_grouped_weight=transformer.moe_single_grouped_weight,
            virtual_pipeline_model_parallel_size=transformer.virtual_pipeline_model_parallel_size,
        )
        # Finalizing a sample-based horizon derives train_iters from train_samples
        # (update_train_iters); the horizon rule checks the one the user chose.
        derived_train_iters = self._finalized and bool(self.train.train_samples)
        self.scheduler.validate_run(
            train_iters=None if derived_train_iters else self.train.train_iters,
            train_samples=self.train.train_samples,
            skip_train=self.validation.skip_train,
            weight_decay=self.optimizer.weight_decay,
        )
        effective._validate_data_section()
        return effective

    def _validate_checkpoint(self) -> None:
        """Check the checkpoint format and optimizer policy against the sections that own the
        other side (ddp, dist, optimizer). Read-only; the CLI runs the same checks from the
        arguments in ``validate_args``."""
        checkpoint, ddp, dist = self.checkpoint, self.ddp, self.dist
        if isinstance(ddp, TorchFullyShardedDataParallelConfig):
            assert checkpoint.ckpt_format in ('torch_dist', 'torch_dcp'), \
                '--use-torch-fsdp2 requires --ckpt-format torch_dist or torch_dcp'
        if checkpoint.ckpt_format == "torch_dcp":
            assert isinstance(ddp, TorchFullyShardedDataParallelConfig), "--ckpt-format torch_dcp is only tested with FSDP."
        if ddp.use_megatron_fsdp:
            assert checkpoint.ckpt_format == "fsdp_dtensor", \
                "Megatron-FSDP requires the `fsdp_dtensor` checkpointing format."
        if checkpoint.ckpt_format == "fsdp_dtensor":
            assert ddp.use_megatron_fsdp, \
                "--ckpt-format fsdp_dtensor is only tested with Megatron FSDP."
        if (
            not dist.use_gloo_process_groups
            and self.optimizer.use_distributed_optimizer
            and self.optimizer.optimizer in ("sgd", "adam")
        ):
            # Legacy checkpointing uses Gloo process groups to collect the full distributed
            # optimizer state in the CPU memory of DP rank 0. Emerging optimizers resolve to
            # the layer-wise path at finalize, which rejects the legacy torch format itself
            # (OptimizerConfig.validate_run).
            assert checkpoint.use_dist_ckpt, (
                '--use-distributed-optimizer without Gloo process groups requires a distributed '
                'checkpoint format (--ckpt-format torch_dist, torch_dcp or fsdp_dtensor): the legacy '
                'torch format gathers the optimizer state through Gloo.'
            )
            if checkpoint.dist_ckpt_optim_fully_reshardable:
                assert not checkpoint.distrib_optim_fully_reshardable_mem_efficient, \
                    '--distrib-optim-fully-reshardable-mem-efficient requires -enable-gloo-process-groups'
        if self.optimizer.overlap_param_gather and checkpoint.save is not None:
            assert checkpoint.save_params_interval is None, \
                '--save-params-interval is not supported with --overlap-param-gather'

    def _validate_ddp_config(self) -> None:
        """Check wrapper requirements without deriving or mutating other configs."""
        # DDP's copy is derived during finalization; recipes only set optimizer policy.
        if self.optimizer.reuse_grad_buf_for_mxfp8_param_ag and not self.ddp.use_megatron_fsdp:
            if self.ddp.grad_buffer_offload:
                raise ValueError(
                    "Gradient-buffer offload is incompatible with "
                    "--reuse-grad-buf-for-mxfp8-param-ag: "
                    "parameters share the gradient-buffer storage that offload releases."
                )
            # With fp4_param_gather, the MXFP8 params are linears that the quant_recipe gives
            # MXFP8 params in an FP4 model.
            assert (
                self.ddp.fp8_param_gather or self.ddp.fp4_param_gather
            ), "Reuse grad buffer only when keeping params in MXFP8."
        transformer = getattr(self.model, "transformer", None)
        if isinstance(self.ddp, TorchFullyShardedDataParallelConfig):
            if self.ddp.use_megatron_fsdp:
                raise ValueError("Torch FSDP2 and Megatron FSDP cannot be used together.")
            if not is_torch_min_version("2.4.0"):
                raise ValueError("Torch FSDP2 requires PyTorch >= 2.4.0.")
            if self.optimizer.use_distributed_optimizer:
                raise ValueError("Torch FSDP2 cannot use the distributed optimizer.")
            if self.optimizer.optimizer not in ("sgd", "adam"):
                raise ValueError("Torch FSDP2 requires the SGD or Adam optimizer.")
        if self.ddp.use_megatron_fsdp:
            if self.optimizer.optimizer not in ("sgd", "adam") and not (
                self.ddp.megatron_fsdp_version == 2 and self.optimizer.optimizer == "muon"
            ):
                raise ValueError(
                    "Megatron FSDP requires the SGD or Adam optimizer, or Muon with MFSDP v2."
                )
        if isinstance(self.ddp, TorchFullyShardedDataParallelConfig) or self.ddp.use_megatron_fsdp:
            if os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS") == "1":
                raise ValueError("FSDP requires CUDA_DEVICE_MAX_CONNECTIONS > 1 or unset.")
            if transformer is not None and transformer.moe_shortcut_connection:
                raise ValueError("FSDP does not support MoE shortcut connections.")
            if transformer is not None and transformer.moe_megakernel_backend == "mok":
                raise ValueError("MOK has not been validated with FSDP.")
        if transformer is not None:
            if self.ddp.fp8_param_gather and not transformer.fp8:
                raise ValueError("FP8 parameter gathering requires FP8 compute.")
            if self.ddp.fp4_param_gather and not transformer.fp4:
                raise ValueError("FP4 parameter gathering requires FP4 compute.")
            if isinstance(self.ddp, TorchFullyShardedDataParallelConfig):
                if transformer.pipeline_model_parallel_size != 1:
                    raise ValueError("Torch FSDP2 does not support pipeline parallelism.")
                if transformer.expert_model_parallel_size != 1:
                    raise ValueError("Torch FSDP2 does not support expert parallelism.")
                if transformer.gradient_accumulation_fusion or transformer.fp16:
                    raise ValueError("Torch FSDP2 does not support fused accumulation or FP16.")
                if self.model.share_embeddings_and_output_weights:
                    raise ValueError("Torch FSDP2 requires untied embeddings and output weights.")
            if self.ddp.use_megatron_fsdp:
                if transformer.moe_single_grouped_weight or transformer.moe_single_grouped_bias:
                    raise ValueError(
                        "Megatron FSDP does not support single grouped MoE parameters."
                    )
                if transformer.dynamic_context_parallel:
                    raise ValueError("Megatron FSDP does not support dynamic context parallelism.")
                sharding = {
                    self.ddp.data_parallel_sharding_strategy,
                    self.ddp.expert_data_parallel_sharding_strategy
                    or self.ddp.data_parallel_sharding_strategy,
                }
                if transformer.init_model_with_meta_device and sharding == {"no_shard"}:
                    raise ValueError("Meta-device initialization requires a sharded FSDP strategy.")
                if "optim_grads_params" in sharding and (
                    self.train.check_weight_hash_across_dp_replicas_interval is not None
                ):
                    raise ValueError(
                        "Fully sharded parameters do not support DP weight-hash checks."
                    )
        if self.ddp.fsdp_manual_registration and not (
            self.ddp.use_megatron_fsdp
            and self.ddp.megatron_fsdp_version == 1
            and self.ddp.nccl_ub
        ):
            raise ValueError(
                "Manual FSDP registration requires Megatron FSDP v1 with NCCL user buffers."
            )


    def _validate_data_section(self) -> None:
        """Cross-section checks for the data section, placed by their inputs.

        With a model section, dataset or not: dynamic CP needs the single loader, and a packing
        scheduler needs per-token loss and ``variable_seq_lengths`` (Core derives the latter at
        construction; a scheduler selected afterwards must set it). With a dataset: the model capacity covers the sample
        length, a value given for one of the fields other sections own
        (``CONTAINER_WRITTEN_FIELDS``) must agree with that section (the container writes them at
        ``finalize()``; the arguments and the saved file leave them at Megatron Core's defaults),
        and ``max_seq_length_per_sample`` describes this run's physical input width, not model
        capacity. Fixed GPT/FIM/SBHD rows must match it; the container fills an unset value from the
        dataset at ``finalize()``. SFT's physical pack width is derived from that maximum;
        real SFT retains pack-level truncation without a separate per-conversation limit.
        With both: SBHD validation excludes a scheduler, a packed varlen dataset needs one, and the
        sample length is a multiple of ``2 * cp`` under context parallelism. Each is the condition
        ``validate_args`` enforces on the CLI; here it holds for a Python or YAML container too.
        ``data_parallel_size`` and the packed-buffer budget need the world size and are checked at
        ``finalize()``.
        """
        transformer = getattr(self.model, "transformer", None)
        if transformer is not None:
            loader_type = self.data.dataloader.dataloader_type
            if getattr(transformer, "dynamic_context_parallel", False) and loader_type not in (
                None,
                "single",
            ):
                raise ValueError(
                    "model.transformer.dynamic_context_parallel=True needs "
                    f"data.dataloader.dataloader_type='single', got {loader_type!r}."
                )
            scheduler = getattr(transformer, "sequence_packing_scheduler", None)
            if scheduler is not None and not getattr(
                transformer, "calculate_per_token_loss", False
            ):
                raise ValueError(
                    f"model.transformer.sequence_packing_scheduler={scheduler!r} needs "
                    "model.transformer.calculate_per_token_loss=True: packed micro-batches carry "
                    "different numbers of trainable tokens, so the per-microbatch mean weights "
                    "them unevenly."
                )
            if scheduler is not None and not getattr(transformer, "variable_seq_lengths", False):
                raise ValueError(
                    f"model.transformer.sequence_packing_scheduler={scheduler!r} needs "
                    "model.transformer.variable_seq_lengths=True: Megatron Core derives it at "
                    "construction, so a scheduler selected afterwards leaves the pipeline on fixed "
                    "shapes while the batch path packs; set both, or select the scheduler when the "
                    "transformer config is constructed."
                )
        dataset = self.data.dataset
        if dataset is None:
            return
        execution_bound = self.model.transformer.max_seq_length_per_sample
        if isinstance(dataset, SFTDatasetConfig) and dataset.packed_sequence_length not in (
            None,
            execution_bound,
        ):
            raise ValueError(
                "data.dataset.packed_sequence_length is derived from "
                "model.transformer.max_seq_length_per_sample; leave it unset"
            )
        dataset_type = resolve_dataset_class(dataset, self.data.dataset_type)
        family = dataset_family_from_type(dataset_type)[0]
        fixed_rows = family in ("gpt", "fim") or (
            family == "varlen" and dataset.varlen_sbhd_validation
        )
        if (
            fixed_rows
            and not isinstance(self.model, (LLaVAModelConfig, T5ModelConfig, MimoBuildConfig))
            and execution_bound is not None
            and execution_bound != dataset.sequence_length
        ):
            raise ValueError(
                "model.transformer.max_seq_length_per_sample must equal "
                "data.dataset.sequence_length for fixed GPT/FIM/SBHD rows; it describes this run's "
                "execution width, not the model's position capacity."
            )
        if dataset_family_from_type(dataset_type)[0] == "sft":
            if (
                not isinstance(dataset, SFTDatasetConfig)
                and execution_bound is not None
                and execution_bound != dataset.sequence_length
            ):
                raise ValueError(
                    "Use SFTDatasetConfig for a model execution width distinct from "
                    "dataset.sequence_length; GPTDatasetConfig emits sequence_length tokens."
                )
            pack_length = (
                (execution_bound or dataset.sequence_length)
                if isinstance(dataset, SFTDatasetConfig)
                else dataset.sequence_length
            )
            transformer = self.model.transformer
            cp_multiple = (
                2 * transformer.context_parallel_size
                if transformer.context_parallel_size > 1
                else 1
            )
            sp_multiple = (
                transformer.tensor_model_parallel_size if transformer.sequence_parallel else 1
            )
            if pack_length % (cp_multiple * sp_multiple):
                raise ValueError(
                    "SFT pack width must satisfy the dataset's CP/SP padding alignment"
                )
            if (
                getattr(self.model, "position_embedding_type", "learned_absolute") == "learned_absolute"
                and self.model.seq_length < pack_length
            ):
                raise ValueError(
                    "Learned position capacity must cover the SFT pack's padded positions"
                )
        capacity = getattr(self.model, "seq_length", None)
        if (
            getattr(self.model, "position_embedding_type", "learned_absolute") == "learned_absolute"
            and isinstance(capacity, int)
            and isinstance(dataset.sequence_length, int)
        ):
            if capacity < dataset.sequence_length:
                raise ValueError(
                    f"model.seq_length ({capacity}, the position-embedding capacity, "
                    "--max-position-embeddings) must be greater than or equal to "
                    f"data.dataset.sequence_length ({dataset.sequence_length}, --seq-length)."
                )
        per_sample = getattr(transformer, "max_seq_length_per_sample", None)
        if (
            isinstance(per_sample, int)
            and isinstance(dataset.sequence_length, int)
            and per_sample < dataset.sequence_length
        ):
            raise ValueError(
                f"model.transformer.max_seq_length_per_sample={per_sample} is smaller than "
                f"data.dataset.sequence_length={dataset.sequence_length}: Megatron Core's "
                "per-sample maximum must cover the dataset's samples (left unset, the container "
                "fills it from the dataset at finalize())."
            )
        validation = self.validation
        if (
            dataset.full_validation is not None
            and dataset.full_validation != validation.full_validation
        ):
            raise ValueError(
                f"data.dataset.full_validation={dataset.full_validation} disagrees with "
                f"validation.full_validation={validation.full_validation}; the container writes "
                "this field at finalize(), leave it unset."
            )
        if (
            dataset.multiple_validation_sets is not None
            and dataset.multiple_validation_sets != validation.multiple_validation_sets
        ):
            raise ValueError(
                f"data.dataset.multiple_validation_sets={dataset.multiple_validation_sets} "
                "disagrees with "
                f"validation.multiple_validation_sets={validation.multiple_validation_sets}; the "
                "container writes this field at finalize(), leave it unset."
            )
        transformer = self.model.transformer
        if (
            dataset.context_parallel_size is not None
            and dataset.context_parallel_size != transformer.context_parallel_size
        ):
            raise ValueError(
                f"data.dataset.context_parallel_size={dataset.context_parallel_size} disagrees "
                "with model.transformer.context_parallel_size="
                f"{transformer.context_parallel_size}; the container writes this field at "
                "finalize(), leave it unset."
            )
        sequence_parallel_size = transformer.tensor_model_parallel_size * int(
            bool(transformer.sequence_parallel)
        )
        if dataset.sequence_parallel_size not in (0, sequence_parallel_size):
            raise ValueError(
                f"data.dataset.sequence_parallel_size={dataset.sequence_parallel_size} disagrees "
                "with the model layout (tensor_model_parallel_size * sequence_parallel = "
                f"{sequence_parallel_size}); the container writes this field at finalize(), leave "
                "it unset."
            )
        dynamic_context_parallel = bool(getattr(transformer, "dynamic_context_parallel", False))
        if dataset.dynamic_context_parallel and not dynamic_context_parallel:
            raise ValueError(
                "data.dataset.dynamic_context_parallel=True disagrees with "
                "model.transformer.dynamic_context_parallel=False; the container writes this field "
                "at finalize(), leave it unset."
            )
        family, _mock = dataset_family_from_type(
            resolve_dataset_class(dataset, self.data.dataset_type)
        )
        scheduler = getattr(transformer, "sequence_packing_scheduler", None)
        if family == "varlen" and dataset.varlen_sbhd_validation and scheduler is not None:
            raise ValueError(
                "data.dataset.varlen_sbhd_validation=True does not use a packing scheduler; "
                f"model.transformer.sequence_packing_scheduler={scheduler!r} must be unset."
            )
        if self.data.yields_unpacked_samples() and scheduler is None:
            raise ValueError(
                "A varlen dataset without SBHD validation emits one unpacked sample per item and "
                "needs model.transformer.sequence_packing_scheduler ('dp_balanced', or "
                "'default_dynamic_cp' under dynamic context parallelism); validate_args selects it "
                "for --use-varlen-dataset, a Python or YAML container sets it explicitly."
            )
        context_parallel_size = transformer.context_parallel_size
        if (
            family != "sft"
            and context_parallel_size > 1
            and dataset.sequence_length % (2 * context_parallel_size)
        ):
            raise ValueError(
                f"data.dataset.sequence_length ({dataset.sequence_length}) must be a multiple of "
                f"2 * model.transformer.context_parallel_size ({context_parallel_size})."
            )

    def _finalize(self) -> None:
        # Apply convenience configs, if provided, as firstmost step so that model, ddp, 
        # and optimizer precision settings are accurate for the rest of finalization.
        if self.mixed_precision is not None:
            self.mixed_precision = get_mixed_precision_config(self.mixed_precision)
            self.mixed_precision.validate()
            self.mixed_precision.setup(self.model, self.optimizer, self.ddp)
        if self.comm_overlap is not None:
            self.comm_overlap.data_parallel_size = self.get_data_parallel_size()
            self.comm_overlap.finalize()
            self.comm_overlap.setup(self.model, self.optimizer, self.ddp)
            # DP-dependent defaults and overrides are now available to validators.
            self.validate()

        # Checkpoint derivations. The conditions are validate_args', and the warning fires only
        # when a value changes, so a CLI run, whose arguments validate_args already normalized,
        # stays silent.
        if self.checkpoint.ckpt_convert_format is not None:
            # A conversion run exits instead of training from random weights.
            self.checkpoint.exit_on_missing_checkpoint = True
        if self.validation.skip_train and self.checkpoint.load_optim:
            from megatron.training.utils import warn_rank_0

            warn_rank_0('enabling --no-load-optim: the run builds no optimizer.')
            self.checkpoint.load_optim = False
        # Resolve model-derived topology before dataset and batch-size calculations,
        # and model precision before deriving the optimizer settings below.
        super()._finalize()
        dataset = self.data.dataset
        transformer = self.model.transformer
        data_parallel_size = None
        if dataset is not None:
            # The world size is known here: data_parallel_size gets the agreement check the other
            # fields got at validation, before anything is written.
            data_parallel_size = self.get_data_parallel_size()
            if self.data.is_sft() and transformer.dynamic_context_parallel:
                # SFT pads each document to DP*CP alignment, then truncates to the pack
                # width. That final width must preserve the same alignment.
                divisor = 2 * data_parallel_size * transformer.context_parallel_size
                if transformer.sequence_parallel:
                    divisor *= transformer.tensor_model_parallel_size
                pack_length = transformer.max_seq_length_per_sample or dataset.sequence_length
                if pack_length % divisor:
                    raise ValueError(
                        f"SFT pack width ({pack_length}) must be divisible by the dynamic "
                        f"CP/SP padding alignment ({divisor})"
                    )
            if dataset.data_parallel_size not in (1, data_parallel_size):
                raise ValueError(
                    f"data.dataset.data_parallel_size={dataset.data_parallel_size} disagrees with "
                    "the model layout and the world size "
                    f"(data_parallel_size={data_parallel_size}); the container writes this field "
                    "at finalize(), leave it unset."
                )
            # The packed-sequence buffer covers one sample: cp ranks, times the data-parallel
            # replicas under default_dynamic_cp (validate_args's rule, which needs the world size).
            scheduler = getattr(transformer, "sequence_packing_scheduler", None)
            budget = getattr(transformer, "max_seqlen_per_dp_cp_rank", None)
            if scheduler is not None and budget is not None:
                total_cp_ranks = transformer.context_parallel_size * (
                    data_parallel_size if scheduler == "default_dynamic_cp" else 1
                )
                input_length = (
                    transformer.max_seq_length_per_sample or dataset.sequence_length
                    if self.data.is_sft()
                    else dataset.sequence_length
                )
                if total_cp_ranks * budget < input_length:
                    raise ValueError(
                        f"The packed-sequence buffer ({total_cp_ranks} ranks * "
                        f"max_seqlen_per_dp_cp_rank {budget} = {total_cp_ranks * budget}) must "
                        f"cover one physical sample ({input_length})."
                    )
        batch_sizes = self._resolve_batch_sizes(self.get_batch_parallel_size())
        optimizer = self._optimizer_with_model_precision()
        changes = {
            name: (getattr(self.optimizer, name), getattr(optimizer, name))
            for name in ("fp16", "bf16", "params_dtype", "fp8_recipe")
            if getattr(self.optimizer, name) != getattr(optimizer, name)
            and not (name == "fp8_recipe" and self.optimizer.fp8_recipe is None)
        }
        if changes:
            logger.warning("Overriding optimizer precision from model config (old, new): %s", changes)
        (
            self.train.global_batch_size,
            self.validation.eval_global_batch_size,
            self.validation.eval_micro_batch_size,
        ) = batch_sizes
        self.optimizer = optimizer
        self.optimizer.finalize_optimizer_config()
        if isinstance(self.ddp, TorchFullyShardedDataParallelConfig):
            if self.ddp.fp8_param_gather and is_te_min_version("2.0.0"):
                logger.warning(
                    "Disabling ddp.fp8_param_gather: Torch FSDP2 does not support FP8 "
                    "parameter gathering with Transformer Engine >= 2.0.0; "
                    "falling back to unquantized parameter gathering."
                )
                self.ddp.fp8_param_gather = False
            if self.ddp.fp4_param_gather and not is_te_min_version("2.7.0.dev0"):
                logger.warning(
                    "Disabling ddp.fp4_param_gather: Torch FSDP2 requires Transformer Engine "
                    ">= 2.7.0.dev0 for FP4 parameter gathering; "
                    "falling back to unquantized parameter gathering."
                )
                self.ddp.fp4_param_gather = False
        if self.train.freeze_all_layers:
            enabled = [name for name in _FROZEN_OPTIMIZER_FLAGS if getattr(self.optimizer, name)]
            if enabled:
                logger.warning(
                    "train.freeze_all_layers: disabling incompatible optimizer settings %s.",
                    enabled,
                )
            for name in enabled:
                setattr(self.optimizer, name, False)
        self.ddp.overlap_param_gather = self.optimizer.overlap_param_gather
        self.ddp.reuse_grad_buf_for_mxfp8_param_ag = (
            self.optimizer.reuse_grad_buf_for_mxfp8_param_ag
        )
        if self.ddp.grad_reduce_in_fp32:
            self.ddp.reduce_scatter_with_fp32_accumulation = False
            self.ddp.gtp_remat_reduce_scatter_with_fp32_accumulation = False
        if self.ddp.use_megatron_fsdp:
            self.ddp.reuse_grad_buf_for_mxfp8_param_ag = False
            self.optimizer.reuse_grad_buf_for_mxfp8_param_ag = False
            if self.ddp.megatron_fsdp_version == 1:
                self.optimizer.use_distributed_optimizer = True
                self.ddp.megatron_fsdp_use_decoupled_grad = (
                    self.optimizer.use_precision_aware_optimizer
                )
                if not self.ddp.disable_symmetric_registration:
                    self.ddp.average_in_collective = False
                if self.ddp.nccl_ub:
                    self.ddp.fsdp_manual_registration = True
            else:
                # V2 owns sharded storage and communication, not DDP's optimizer/overlap path.
                self.optimizer.use_distributed_optimizer = False
                self.optimizer.overlap_param_gather = False
                self.optimizer.overlap_param_gather_with_optimizer_step = False
                self.ddp.overlap_param_gather = False
                self.ddp.overlap_grad_reduce = False
                self.ddp.fsdp_all_gather_in_start_param_sync = False
        # Optimizer selection is owned by OptimizerConfig; DDP needs its resolved layout.
        self.ddp.use_distributed_optimizer = self.optimizer.use_distributed_optimizer or (
            not isinstance(self.ddp, TorchFullyShardedDataParallelConfig)
            and not self.ddp.use_megatron_fsdp
            and self.optimizer.use_layer_wise_distributed_optimizer
        )
        if transformer is not None:
            transformer.fp8_param = self.ddp.fp8_param_gather
            transformer.fp4_param = self.ddp.fp4_param_gather
            # Capture eval-mode local CUDA graphs only for runs that replay them: periodic
            # validation (the root adds RL logprobs computed with training graphs).
            validation = self.validation
            if validation.eval_interval and (validation.eval_iters or validation.full_validation):
                transformer.cuda_graph_capture_eval = True
            if transformer.virtual_pipeline_model_parallel_size is None:
                self.ddp.align_param_gather = False
            if self.ddp.use_megatron_fsdp:
                if self.ddp.megatron_fsdp_version == 2:
                    if transformer.gradient_accumulation_fusion:
                        logger.warning(
                            "Disabling model.transformer.gradient_accumulation_fusion: "
                            "Megatron FSDP v2 does not support gradient accumulation fusion."
                        )
                    transformer.gradient_accumulation_fusion = False
                    if transformer.deallocate_pipeline_outputs:
                        logger.warning(
                            "Disabling model.transformer.deallocate_pipeline_outputs: "
                            "Megatron FSDP v2 requires pipeline output storage for autograd."
                        )
                    transformer.deallocate_pipeline_outputs = False
                if transformer.cuda_graph_impl != "none":
                    self.ddp.megatron_fsdp_cuda_graph_mode = True
                    if transformer.cuda_graph_impl == "full_iteration":
                        self.ddp.fsdp_all_gather_in_start_param_sync = False
        # NaNs signal overflow to FP16 dynamic loss scaling; fake groups cannot
        # perform numerical validation. Loss and gradient checks otherwise remain independent.
        fp16 = transformer.fp16 if transformer is not None else self.optimizer.fp16
        if self.dist.fake_process_group or (fp16 and not self.optimizer.loss_scale):
            self.rerun_state_machine.check_for_nan_in_loss = False
            self.ddp.check_for_nan_in_grad = False
        if self.rerun_state_machine.result_rejected_tracker_filename is not None:
            skipped = RerunStateMachine.get_skipped_iterations_from_tracker_file(
                self.rerun_state_machine.result_rejected_tracker_filename
            )
            # Assign a new list: the CLI adapter may still share its original list with args.
            self.train.iterations_to_skip = self.train.iterations_to_skip + [
                iteration for iteration in skipped if iteration not in self.train.iterations_to_skip
            ]
        self.scheduler.finalize_scheduler_config(self.optimizer.weight_decay)
        if dataset is not None:
            # Fields other sections own (CONTAINER_WRITTEN_FIELDS): the validation flags
            # from the validation config, the layout from the required model config.
            if transformer.max_seq_length_per_sample is None:
                transformer.max_seq_length_per_sample = dataset.sequence_length
            if isinstance(dataset, SFTDatasetConfig):
                dataset.packed_sequence_length = transformer.max_seq_length_per_sample
            dataset.full_validation = self.validation.full_validation
            dataset.multiple_validation_sets = self.validation.multiple_validation_sets
            dataset.data_parallel_size = data_parallel_size
            dataset.context_parallel_size = transformer.context_parallel_size
            dataset.sequence_parallel_size = transformer.tensor_model_parallel_size * int(
                bool(transformer.sequence_parallel)
            )
            dataset.dynamic_context_parallel = bool(
                getattr(transformer, "dynamic_context_parallel", False)
            )
        # After the dataset fields: a token-based batch size schedule reads the SFT pack width.
        self._resolve_scheduler_step_fields()
        self.data.finalize()
        self.ddp.finalize()


def _build_step_batch_size_calculator(
    cfg: PretrainConfigContainer,
) -> StepBatchsizeNumMicroBatchesCalculator:
    """Build a private calculator for ``cfg.train.step_batch_size_schedule``.

    ``finalize()`` runs before ``initialize_training_runtime_services`` creates the global
    calculator. This one takes the same inputs.
    """
    train = cfg.train
    return StepBatchsizeNumMicroBatchesCalculator(
        micro_batch_size=train.micro_batch_size,
        data_parallel_size=cfg.get_batch_parallel_size(),
        decrease_batch_size_if_needed=train.decrease_batch_size_if_needed,
        # Rank 0 logs the schedule. The global calculator does that at startup.
        rank=-1,
        schedule=train.step_batch_size_schedule,
        seq_length=get_training_data_sequence_length(cfg),
    )


def _get_samples_for_iterations(
    calculator: StepBatchsizeNumMicroBatchesCalculator, num_iterations: float
) -> float:
    """Return the samples consumed by the first ``num_iterations`` training iterations.

    Walks ``calculator`` the way the training loop advances the global one. The fractional
    part of ``num_iterations`` uses the next iteration's batch and a negative count uses the
    first batch, so a one-entry schedule gives ``num_iterations * global_batch_size``.
    """
    full_iterations = max(int(num_iterations), 0)
    consumed_samples = 0
    for _ in range(full_iterations):
        calculator.update(consumed_samples, consistency_check=False)
        consumed_samples += calculator.get_current_global_batch_size()
    calculator.update(consumed_samples, consistency_check=False)
    next_batch_size = calculator.get_current_global_batch_size()
    consumed_samples += (num_iterations - full_iterations) * next_batch_size
    return consumed_samples


def update_train_iters(train: TrainingConfig, *, seq_length: int | None = None) -> None:
    """Resolve the sample-based horizon, using seq_length to convert token thresholds.

    Without seq_length, schedule thresholds are interpreted as sample counts.
    """
    # Imported lazily: megatron.training.utils imports megatron.training.config.
    from megatron.training.utils import print_rank_0

    # For iteration-based training, we don't need to do anything
    if train.train_iters:
        return

    if train.step_batch_size_schedule is not None:
        # Local instance: finalize() may run before the global calculator
        # exists, and this count must not change one that is already there.
        calculator = StepBatchsizeNumMicroBatchesCalculator(
            rank=-1,
            micro_batch_size=train.micro_batch_size,
            data_parallel_size=1,
            decrease_batch_size_if_needed=train.decrease_batch_size_if_needed,
            schedule=train.step_batch_size_schedule,
            seq_length=seq_length,
        )
        iterations = 0
        consumed_samples = 0
        while consumed_samples < train.train_samples:
            calculator.update(consumed_samples, consistency_check=False)
            consumed_samples += calculator.get_current_global_batch_size()
            iterations += 1
        train.train_iters = iterations
    else:
        # Constant batch size with sample-based training.
        train.train_iters = train.train_samples // train.global_batch_size

    print_rank_0(f'setting training iterations to {train.train_iters}')


@dataclass(kw_only=True)
class InferenceConfigContainer(ConfigContainerBase):
    """Container for inference entry points.

    This is the inference counterpart to :class:`PretrainConfigContainer`. It holds only the
    configs that inference actually needs and is intentionally shaped differently from the
    training container: there is no optimizer, LR schedule, train/validation loop, DDP, rerun
    state machine, or straggler detection.

    Explicitly NOT included (relative to ``PretrainConfigContainer``): ``TrainingConfig``,
    ``OptimizerConfig``, ``SchedulerConfig``, ``ValidationConfig``,
    ``DistributedDataParallelConfig``, ``RerunStateMachineConfig``, ``StragglerDetectionConfig``.
    """

    model: ModelConfig | BertModelConfig | T5ModelConfig | LLaVAModelConfig | MimoBuildConfig | None
    """Model to load, or None for args-only entrypoints without model inputs."""

    checkpoint: CheckpointConfig
    """Checkpoint configuration used to load model weights; ``load=None`` for a deployment whose
    weights come from an in-process training model (the RL rollout engine)."""

    inference: InferenceSetupConfig
    """Declarative inference settings (the serializable, args-shaped layer). Use
    ``InferenceSetupConfig.to_inference_config(model, ...)`` to build the runtime
    ``megatron.core.inference.config.InferenceConfig`` consumed by the engine."""

    dist: DistributedInitConfig = field(default_factory=DistributedInitConfig)
    rng: RNGConfig = field(default_factory=RNGConfig)
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    logger: LoggerConfig = field(default_factory=LoggerConfig)
    profiling: ProfilingConfig = field(default_factory=ProfilingConfig)

    def _finalize(self) -> None:
        super()._finalize()
        if self.checkpoint.ckpt_convert_format is not None:
            # A conversion run (the checkpoint converters bootstrap through this container) exits
            # instead of loading random weights, as validate_args derives it.
            self.checkpoint.exit_on_missing_checkpoint = True


# Transformer fields in which an RL rollout deployment's layout can differ from training's:
# the overridable parallelism, plus the CP that context-parallel training forces to 1.
ROLLOUT_LAYOUT_FIELDS = (
    "tensor_model_parallel_size",
    "pipeline_model_parallel_size",
    "expert_model_parallel_size",
    "expert_tensor_parallel_size",
    "context_parallel_size",
)


def rollout_model_is_separate(
    inference_container: InferenceConfigContainer, training_model_cfg: ModelConfig | None
) -> bool:
    """Whether rollouts need their own model instead of the training model.

    True for disaggregated shards, or for a deployment layout that differs from the training
    model's in TP, PP, EP, expert TP or CP. When either side has no transformer section, a
    distinct model config object counts as separate.
    """
    if spec_declares_disaggregation(inference_container.inference.inference_shards):
        return True
    deployment, training = inference_container.model, training_model_cfg
    layouts = (getattr(deployment, "transformer", None), getattr(training, "transformer", None))
    if None in layouts:
        return deployment is not training
    return any(
        getattr(layouts[0], name) != getattr(layouts[1], name) for name in ROLLOUT_LAYOUT_FIELDS
    )


@dataclass(kw_only=True)
class AlgorithmConfigContainer(ConfigContainerBase):
    """Container for the algorithm sections a run adds on top of `training`.

    The root container holds each section's rules against the run's other containers.
    """

    rl: RLConfig | None = None
    """The RL loop's section; `None` for a run without RL."""

    distillation: DistillationConfig | None = None
    """ModelOpt knowledge distillation (teacher and loss). `None` disables it."""

    offline_distillation: OfflineDistillationConfig | None = None
    """Offline logits KD: exactly one of teacher_save or student_load. `None` disables it."""

    def to_dict(self, **section_overrides: Mapping[str, Any]) -> dict[str, Any]:
        """The document holds only the sections the run has, as the root holds only its members."""
        document = super().to_dict(**section_overrides)
        return {key: value for key, value in document.items() if value is not None}


@dataclass(kw_only=True)
class RootConfigContainer(ConfigContainerBase):
    """Container of config containers: a run's whole configuration, saved as `run_config.yaml`.

    Each member is itself a container (the other containers hold config sections).
    A training run sets `training`, an inference run sets `inference`,
    an RL run sets `training`, `inference`, and `algorithm`,
    a distillation run sets `training` and `algorithm`.

    A run config saved before this type, one container serialized flat, still loads through
    `megatron.training.utils.checkpoint_utils.run_config_sections` (backwards compatibility).
    """

    training: PretrainConfigContainer | None = None
    """The training sections; for a training or RL run, the run config the loop reads."""

    inference: InferenceConfigContainer | None = None
    """An inference or converter process's sections, or an RL run's rollout engine deployment."""

    algorithm: AlgorithmConfigContainer | None = None
    """The algorithm sections a run adds on top of `training` (RL, distillation)."""

    def validate(self) -> None:
        """Validate every member and check the rules between them."""
        if self.training is None and self.inference is None:
            raise ValueError("A root container needs a training or an inference container.")
        if self.algorithm is not None and self.training is None:
            raise ValueError("Algorithm sections apply to a training container.")
        if self.training is not None:
            sections = {f.name for f in dataclass_fields(AlgorithmConfigContainer) if f.init}
            misplaced = sorted(sections & vars(self.training).keys())
            if misplaced:
                raise ValueError(
                    f"{misplaced} set on the training container, where nothing reads it. "
                    "Algorithm sections go under the run's root: "
                    "RootConfigContainer(training=..., algorithm=AlgorithmConfigContainer(...))."
                )
        self._validate_rl()
        validated = None
        if self.training is not None:
            # The training container cannot see the algorithm sections: it is told whether the
            # run builds an optimizer, and checks the load policy finalization derives from it.
            # It returns the container its rules ran on, with the settings as they will run.
            validated = self.training._validate(builds_optimizer=self.builds_optimizer())
        if self.inference is not None:
            self.inference.validate()
        if self.algorithm is not None:
            self.algorithm.validate()
        # After the members: the distillation section's own validation resolves the teacher.
        self._validate_distillation(validated)
        self._validate_offline_distillation()

    def _finalize(self) -> None:
        """Apply the derivations between the members, then finalize the members."""
        self._finalize_rl()
        self._finalize_offline_distillation()
        # Training last: an RL run finalizes its rollout deployment before training.
        for member in (self.inference, self.algorithm, self.training):
            if member is not None:
                member.finalize()

    def builds_optimizer(self) -> bool:
        """Whether training setup builds the optimizer and its DDP wrapper: not under
        `skip_train`, and not when the RL section skips it (`rl_skip_optimizer`)."""
        if self.training is None:
            return False
        rl = None if self.algorithm is None else self.algorithm.rl
        rl_skips_optimizer = rl is not None and rl.perform_rl_step and rl.rl_skip_optimizer
        return not (self.training.validation.skip_train or rl_skips_optimizer)

    def _validate_rl(self, global_batch_size: int | None = None) -> None:
        """Check the RL section against the training container and the rollout deployment,
        with the supplied or the configured training batch size."""
        rl = None if self.algorithm is None else self.algorithm.rl
        if rl is None:
            return
        training, inference = self.training, self.inference
        if inference is None:
            raise ValueError("An RL run needs an inference container for its rollout engine.")
        if not inference.tokenizer.same_tokenizer(training.tokenizer):
            # For now, the rollout engine's token ids and log probabilities feed the training loss.
            raise ValueError("The rollout deployment's tokenizer must match the training one.")
        # What the rollout model builders (`megatron.rl.training_setup`) rely on.
        if inference.checkpoint.load is not None:
            raise ValueError(
                "The rollout deployment serves the training weights: leave its "
                "checkpoint.load unset."
            )
        layouts = (
            getattr(inference.model, "transformer", None),
            getattr(training.model, "transformer", None),
        )
        if None not in layouts:
            if spec_declares_disaggregation(inference.inference.inference_shards):
                # Each shard takes its layout from the shard specification.
                if any(
                    getattr(layouts[0], name) != getattr(layouts[1], name)
                    for name in ROLLOUT_LAYOUT_FIELDS
                ):
                    raise ValueError(
                        "Disaggregated inference shards set each rank's parallelism: the "
                        "rollout deployment's model must keep the training layout."
                    )
            elif layouts[0].context_parallel_size > 1:
                raise ValueError(
                    "Rollout inference does not support context parallelism: the rollout "
                    "deployment's model needs context_parallel_size=1."
                )
        if global_batch_size is None:
            global_batch_size = training.train.global_batch_size
        # The offload `_finalize_rl` will request, checked like the offload the DDP section
        # requests (`PretrainConfigContainer._validate_ddp_config`).
        if (
            rl.requires_grad_buffer_offload
            and training.optimizer.reuse_grad_buf_for_mxfp8_param_ag
            and not training.ddp.use_megatron_fsdp
        ):
            raise ValueError(
                "Gradient-buffer offload is incompatible with "
                "--reuse-grad-buf-for-mxfp8-param-ag: "
                "parameters share the gradient-buffer storage that offload releases."
            )
        transformer = getattr(training.model, "transformer", None)
        cuda_graph_impl = None if transformer is None else transformer.cuda_graph_impl
        rl.validate_run(
            cuda_graph_impl=cuda_graph_impl,
            recompute_granularity=getattr(transformer, "recompute_granularity", None),
            micro_batch_size=training.train.micro_batch_size,
            global_batch_size=global_batch_size,
            train_iters=training.train.train_iters,
            train_samples=training.train.train_samples,
            skip_train=training.validation.skip_train,
            load_optim=training.checkpoint.load_optim,
            save_interval=training.checkpoint.save_interval,
            exit_interval=training.train.exit_interval,
        )
        if rl.rl_offload_inference_model_weights and not rollout_model_is_separate(
            inference, training.model
        ):
            raise ValueError(
                "--rl-offload-inference-model-weights requires a separate inference model: "
                "disaggregated --inference-shards or a rollout layout that differs from "
                "training's (an --rl-inference-* value equal to training's shares the model)."
            )

    def _finalize_rl(self) -> None:
        """Apply the RL section to the training container, before the members finalize."""
        rl = None if self.algorithm is None else self.algorithm.rl
        if rl is None:
            return
        training = self.training
        global_batch_size, _, _ = training._resolve_batch_sizes(training.get_batch_parallel_size())
        self._validate_rl(global_batch_size)
        if rl.requires_grad_buffer_offload:
            # Applied before the training container finalizes its DDP section.
            training.ddp.grad_buffer_offload = True
        transformer = getattr(training.model, "transformer", None)
        if rl.rl_training_cuda_graphs and transformer is not None:
            # RL logprobs computed with training graphs replay the eval-mode local CUDA graphs.
            transformer.cuda_graph_capture_eval = True
        if not self.builds_optimizer() and training.checkpoint.load_optim:
            # No optimizer, no optimizer state to load. The training container derives this
            # for skip_train itself; the RL section's skip is known here only.
            from megatron.training.utils import warn_rank_0

            warn_rank_0('enabling --no-load-optim: the run builds no optimizer.')
            training.checkpoint.load_optim = False

    def _validate_distillation(self, training: PretrainConfigContainer | None) -> None:
        """Check distillation against the student model and training settings."""
        distillation = None if self.algorithm is None else self.algorithm.distillation
        if distillation is None:
            return
        if training.model is not None:
            validate_distillation_student(distillation, training.model)
        if training.train.manual_gc:
            raise ValueError("ModelOpt distillation is incompatible with manual_gc.")

    def _validate_offline_distillation(self) -> None:
        """Check offline KD against the training, checkpoint, distillation and data sections."""
        algorithm = self.algorithm
        offline_kd_cfg = None if algorithm is None else algorithm.offline_distillation
        if offline_kd_cfg is None:
            return
        training = self.training
        if (
            training.train.rampup_batch_size is not None
            or training.train.step_batch_size_schedule is not None
            or training.train.decrease_batch_size_if_needed
        ):
            raise ValueError(
                "Offline distillation requires a fixed global batch size (no rampup_batch_size, "
                "step_batch_size_schedule or decrease_batch_size_if_needed)."
            )
        if offline_kd_cfg.teacher_save is not None:
            checkpoint = training.checkpoint
            # Logits are flushed with each checkpoint save, and resuming reads progress from save.
            if checkpoint.save is None:
                raise ValueError("teacher_save requires checkpoint.save.")
            if not checkpoint.async_save or not checkpoint.use_persistent_ckpt_worker:
                raise ValueError(
                    "teacher_save requires checkpoint.async_save and use_persistent_ckpt_worker."
                )
        elif algorithm.distillation is not None:
            raise ValueError("student_load cannot be combined with online ModelOpt distillation.")
        if training.data.dataset is None:
            raise ValueError("Offline distillation requires cfg.data.dataset for cache identity.")

    def _finalize_offline_distillation(self) -> None:
        """Warn once about saving teacher logits from a model that still trains."""
        algorithm = self.algorithm
        offline_kd_cfg = None if algorithm is None else algorithm.offline_distillation
        if (
            offline_kd_cfg is not None
            and offline_kd_cfg.teacher_save is not None
            and not self.training.train.freeze_all_layers
        ):
            logger.warning(
                "offline_distillation.teacher_save without train.freeze_all_layers: the LM loss "
                "is still computed and gradients update the model while logits are saved. This "
                "is intended only when saving logits during active training; for a frozen "
                "teacher, set train.freeze_all_layers (--freeze-all-layers)."
            )

    @classmethod
    def wrap(cls, run_config: ConfigContainerBase) -> "RootConfigContainer":
        """Return a run's root container: a root as is, a lone run config as the matching member."""
        if isinstance(run_config, cls):
            return run_config
        if isinstance(run_config, PretrainConfigContainer):
            return cls(training=run_config)
        if isinstance(run_config, InferenceConfigContainer):
            return cls(inference=run_config)
        raise TypeError(
            "A run config is a PretrainConfigContainer or an InferenceConfigContainer, "
            f"got {type(run_config).__qualname__}"
        )

    @property
    def run_config(self) -> PretrainConfigContainer | InferenceConfigContainer | None:
        """The container the process runs on: `training`, else `inference`."""
        return self.training if self.training is not None else self.inference

    def to_dict(self, **section_overrides: Mapping[str, Any]) -> dict[str, Any]:
        """The document holds only the members the run has. Section overrides (a checkpoint save's
        own directory and format) reach the member that is the run config."""
        document = {key: value for key, value in super().to_dict().items() if value is not None}
        if section_overrides:
            if self.run_config is None:
                raise ValueError(
                    "RootConfigContainer has no run config member to apply overrides to"
                )
            owner = "training" if self.training is not None else "inference"
            document[owner] = self.run_config.to_dict(**section_overrides)
        return document
