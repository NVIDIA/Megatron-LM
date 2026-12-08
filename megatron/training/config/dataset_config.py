# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The ``data`` section of ``PretrainConfigContainer``: Megatron Core's GPT dataset config, the loader
settings and the dataset class.

``DataConfig.dataset`` is Core's ``GPTDatasetConfig`` or its FIM subclass, or training's
``SFTDatasetConfig`` / ``VarlenDatasetConfig``, the object ``BlendedMegatronDatasetBuilder`` consumes,
constructed from the arguments or
a YAML file before the tokenizer exists: nothing runs at construction, Core's checks that need no
tokenizer (``validate_without_tokenizer()``) run at ``cfg.validate()``, and the complete
``validate()``, which needs the tokenizer, runs in ``DataConfig.bind_tokenizer`` once the runtime
services bind the run's tokenizer (the builder runs it again before building).
``random_seed`` is Core's required constructor argument, filled from ``--seed`` by the factory and
saved with the section. Parallel layout, validation flags and SFT's physical pack width are owned
by other container sections: the container writes them at ``finalize()``
(``CONTAINER_WRITTEN_FIELDS``) and they are not serialized with the section.

``DataConfig`` groups the dataset config, the ``DataloaderConfig`` and ``dataset_type``, the dataset
class the builder instantiates (``GPTDataset``, ``MockGPTDataset``, ``GPTFIMDataset``, ...). One rule
serves every GPT entry point: the args-to-config factory forwards every data argument, the class
follows the family flags, and the provider hands ``cfg.data.dataset`` to the builder unchanged.
The loop reads the section through its predicates (``is_sft()``, ``has_cu_seqlens()``,
``use_per_sequence_balancing()``, ``yields_unpacked_samples()``) and the dataset's fields, never
through ``args``. GPT uses ``sequence_length`` for chunking. Real SFT keeps pack-level truncation:
its ``packed_sequence_length`` is derived from the model's execution bound at finalization,
without introducing a per-conversation truncation policy.
Callback applications resolve their model input width before startup, including image expansion
for VLMs. The model's positional capacity is independent of these dataset and execution lengths.
Entry points with their own data pipeline carry a loader-only section (``dataset is None``) and
nothing here runs for them.

DatasetConfig implementations (including Bridge SFT datasets) use their own source builder and
collator while sharing this same data section and native DataloaderConfig. Their runtime tokenizer
is bound on this section, not serialized with the dataset. Loader compatibility is checked here;
model/data length and parallelism consistency are checked by the run container.
"""

import logging
from dataclasses import dataclass, field, fields
from typing import Any, Literal, get_args

from megatron.core.datasets.blended_megatron_dataset_config import BlendedMegatronDatasetConfig
from megatron.core.datasets.gpt_dataset import GPTDataset, GPTDatasetConfig, MockGPTDataset
from megatron.core.datasets.gpt_fim_dataset import GPTFIMDataset, GPTFIMDatasetConfig
from megatron.training.config.utils import serialize_value
from megatron.training.datasets.base import DatasetConfig
from megatron.training.datasets.sft_dataset import MockSFTDataset, SFTDataset, SFTDatasetConfig
from megatron.training.datasets.varlen_dataset import (
    MockVarlenDataset,
    VarlenDataset,
    VarlenDatasetConfig,
)

DataloaderType = Literal["single", "cyclic", "external"]
"""The loader kinds; the CLI choices of ``--dataloader-type`` come from this annotation."""
DATALOADER_TYPES = get_args(DataloaderType)
# Family -> (dataset class, mock dataset class or None): the legacy family flags select the class
# and DataConfig.validate() checks the class against the config.
DATASET_CLASSES: dict[str, tuple[type, type | None]] = {
    "gpt": (GPTDataset, MockGPTDataset),
    "fim": (GPTFIMDataset, None),
    "varlen": (VarlenDataset, MockVarlenDataset),
    "sft": (SFTDataset, MockSFTDataset),
}
DATASET_FAMILIES = tuple(DATASET_CLASSES)

# Fields of the dataset config that other container sections own: the physical pack width and
# parallel layout (the model config), and validation flags. PretrainConfigContainer writes them at
# finalize(), the container-oriented factory leaves them unset and the section serializes without
# them: they are recorded once, in their owning sections.
CONTAINER_WRITTEN_FIELDS = (
    "packed_sequence_length",
    "data_parallel_size",
    "context_parallel_size",
    "sequence_parallel_size",
    "dynamic_context_parallel",
    "multiple_validation_sets",
    "full_validation",
)


def upgrade_legacy_dataset_section(section: dict) -> dict:
    """Move saved union-schema dataset fields to the class selected by dataset_type.

    Only known legacy targets/fields are handled. Unknown fields remain for strict
    deserialization to reject. This is a load-boundary adapter, not runtime derivation.
    """
    dataset = section.get("dataset")
    if not isinstance(dataset, dict):
        return section
    targets = {
        f"{cls.__module__}.{cls.__qualname__}": cls
        for cls in (GPTDatasetConfig, GPTFIMDatasetConfig, SFTDatasetConfig)
    }
    old_cls = targets.get(dataset.get("_target_"))
    if old_cls is None:
        return section
    selected = section.get("dataset_type")
    if isinstance(selected, dict):
        selected = selected.get("_target_")
    config_cls = old_cls
    for family, pair in DATASET_CLASSES.items():
        if any(
            cls is not None
            and (selected is cls or selected == f"{cls.__module__}.{cls.__qualname__}")
            for cls in pair
        ):
            config_cls = {
                "gpt": GPTDatasetConfig,
                "fim": GPTFIMDatasetConfig,
                "sft": SFTDatasetConfig,
                "varlen": VarlenDatasetConfig,
            }[family]
            break
    # Only the former union GPT schema could represent another family.
    if old_cls is not GPTDatasetConfig and config_cls is not old_cls:
        return section
    expected = {item.name for item in fields(config_cls)}
    legacy = (
        {item.name for item in fields(GPTDatasetConfig)}
        | set(CONTAINER_WRITTEN_FIELDS)
        | {
            "sft_mock_dataset_config_json",
            "varlen_mock_dataset_config_json",
            "varlen_sbhd_validation",
            "token_dtype_code",
        }
    )
    dataset = dict(dataset)
    removed = (dataset.keys() & legacy) - expected
    real_online_targets = {
        f"{cls.__module__}.{cls.__qualname__}" for cls in (SFTDataset, VarlenDataset)
    }
    if config_cls in (SFTDatasetConfig, VarlenDatasetConfig) and (
        selected is SFTDataset or selected is VarlenDataset or selected in real_online_targets
    ):
        for name in ("reset_position_ids", "reset_attention_mask", "create_attention_mask"):
            if dataset.get(name):
                raise ValueError(f"{config_cls.__name__} does not support {name}=True")
    if removed:
        logging.getLogger(__name__).warning(
            "Dropping legacy fields not consumed by %s: %s", config_cls.__name__, sorted(removed)
        )
        for name in removed:
            dataset.pop(name)
    dataset["_target_"] = f"{config_cls.__module__}.{config_cls.__qualname__}"
    return {**section, "dataset": dataset}


@dataclass(kw_only=True)
class DataloaderConfig:
    """Settings for building torch DataLoaders on top of a dataset."""

    dataloader_type: DataloaderType | None = None
    """Single pass vs multiple pass data loader. 'external' passes the dataset through unchanged.
    Unset selects 'single'."""

    num_workers: int = 2
    """Dataloader number of workers."""

    data_sharding: bool = True
    """Shard the dataset per data-parallel rank before shuffling (cyclic sampler only)."""

    pin_memory: bool = True
    """Pin host memory in the torch DataLoader."""

    persistent_workers: bool = True
    """Keep DataLoader workers alive between epochs. Forced to False when num_workers == 0."""

    drop_last: bool = True
    """Drop the last incomplete batch (single sampler)."""

    prefetch_factor: int | None = None
    """Batches prefetched per worker; None keeps PyTorch's default. Ignored without workers."""

    multiprocessing_context: str | None = None
    """Worker start method; None keeps PyTorch's default. Ignored without workers."""

    num_val_workers: int | None = None
    """Optional validation-worker override for external loaders such as Energon."""

    def validate(self) -> None:
        """Check the loader settings without mutation."""
        if self.dataloader_type is not None and self.dataloader_type not in DATALOADER_TYPES:
            raise ValueError(
                f"dataloader_type must be one of {DATALOADER_TYPES}, got {self.dataloader_type!r}."
            )
        if self.num_workers < 0:
            raise ValueError(f"num_workers must be non-negative, got {self.num_workers}.")
        if self.prefetch_factor is not None and self.prefetch_factor < 1:
            raise ValueError("prefetch_factor must be positive when set.")
        if self.multiprocessing_context not in (None, "fork", "spawn", "forkserver"):
            raise ValueError("multiprocessing_context must be fork, spawn, forkserver, or None.")
        if self.num_val_workers is not None and self.num_val_workers < 0:
            raise ValueError("num_val_workers must be non-negative when set.")

    def finalize(self) -> None:
        """Apply the loader defaults (idempotent): unset type -> 'single', no workers -> no
        persistent workers."""
        if self.dataloader_type is None:
            self.dataloader_type = "single"
        if self.num_workers == 0 and self.persistent_workers:
            self.persistent_workers = False


def dataset_type_from_family(family: str, mock: bool) -> type | None:
    """The dataset class of a family, or its mock class (``None`` when the family has none); the
    inverse of ``dataset_family_from_type``."""
    if family not in DATASET_CLASSES:
        raise ValueError(f"dataset family must be one of {DATASET_FAMILIES}, got {family!r}.")
    real, mock_class = DATASET_CLASSES[family]
    return mock_class if mock else real


def dataset_family_from_type(dataset_type: Any) -> tuple[str, bool]:
    """``(family, is_mock)`` of one of the seven supported dataset classes; the inverse of
    ``dataset_type_from_family``."""
    for family, (real, mock_class) in DATASET_CLASSES.items():
        if dataset_type is real:
            return family, False
        if mock_class is not None and dataset_type is mock_class:
            return family, True
    known = sorted(
        cls.__name__ for pair in DATASET_CLASSES.values() for cls in pair if cls is not None
    )
    raise ValueError(
        f"dataset_type must be one of the dataset classes {known} (in YAML: "
        "{_target_: <module>.<class>, _call_: false}), got "
        f"{getattr(dataset_type, '__name__', dataset_type)!r}."
    )


def has_data_source(dataset: BlendedMegatronDatasetConfig) -> bool:
    """Whether a blend is declared: the inverse of Megatron Core's ``mock``."""
    return not dataset.mock


def is_packed_sequence(dataset_type: type, dataset: BlendedMegatronDatasetConfig) -> bool:
    """Packed (THD) samples: built on every pipeline stage, and get_batch expects cu_seqlens."""
    family, _mock = dataset_family_from_type(dataset_type)
    if family == "sft":
        return True
    if family == "varlen":
        return not dataset.varlen_sbhd_validation
    return False


def resolve_dataset_class(
    dataset: BlendedMegatronDatasetConfig | None, dataset_type: type | None
) -> type | None:
    """The dataset class the config entails, or the given one checked against the config.

    Read-only: ``DataConfig.validate()`` calls it and ``DataConfig.finalize()`` commits its result.
    With no class given, a ``GPTFIMDatasetConfig`` with a source resolves to ``GPTFIMDataset``, a
    plain config with a source to ``GPTDataset`` and a plain config without one to
    ``MockGPTDataset``. SFT and Varlen configs resolve to their respective families. An
    explicit class must match the config (mock without a source, real with one, the FIM class with
    the FIM config); nothing is silently rewritten.
    """
    if dataset is None:
        if dataset_type is not None:
            raise ValueError("dataset_type needs a dataset: cfg.data.dataset is None.")
        return None
    source = has_data_source(dataset)
    if isinstance(dataset, GPTFIMDatasetConfig):
        config_family = "fim"
    elif isinstance(dataset, GPTDatasetConfig):
        config_family = "gpt"
    elif isinstance(dataset, SFTDatasetConfig):
        config_family = "sft"
    elif isinstance(dataset, VarlenDatasetConfig):
        config_family = "varlen"
    else:
        raise TypeError(f"Unsupported dataset config: {type(dataset).__name__}")
    if dataset_type is None:
        family = config_family
        dataset_type = dataset_type_from_family(family, mock=not source)
        if dataset_type is None:
            raise ValueError(
                f"No data source is declared and there is no mock dataset for the {family} "
                "family; declare blend or blend_per_split."
            )
    family, mock = dataset_family_from_type(dataset_type)
    real, mock_class = DATASET_CLASSES[family]
    if mock and source:
        raise ValueError(
            f"{dataset_type.__name__} is a mock dataset and takes no data source; drop blend / "
            f"blend_per_split or select {real.__name__}."
        )
    if not mock and not source:
        if mock_class is not None:
            hint = f"select {mock_class.__name__} for mock data"
        else:
            hint = f"there is no mock dataset for the {family} family"
        raise ValueError(
            f"{dataset_type.__name__} needs a data source (blend or blend_per_split); {hint}."
        )
    if family != config_family:
        raise ValueError(
            f"{type(dataset).__name__} requires the {config_family} dataset family, "
            f"got {dataset_type.__name__}."
        )
    if isinstance(dataset, VarlenDatasetConfig) and dataset.varlen_sbhd_validation and mock:
        raise ValueError("varlen_sbhd_validation requires real data (VarlenDataset, not its mock).")
    return dataset_type


@dataclass(kw_only=True)
class DataConfig:
    """``PretrainConfigContainer.data``: the dataset config, the loader settings, the dataset class.

    ``dataset is None`` is the loader-only section of entry points with their own data pipeline;
    nothing dataset-related is validated, bound or built for it.
    """

    dataset: BlendedMegatronDatasetConfig | DatasetConfig | None = None
    """Core GPT/FIM/SFT/Varlen settings, or a dataset-only custom source-builder config."""

    dataloader: DataloaderConfig = field(default_factory=DataloaderConfig)
    """Loader settings."""

    dataset_type: type | None = None
    """The dataset class the builder instantiates (``GPTDataset``, ``MockGPTDataset``,
    ``GPTFIMDataset``, ``SFTDataset``, ``MockSFTDataset``, ``VarlenDataset``, ``MockVarlenDataset``).
    Resolved at ``finalize()`` when unset. In YAML: ``{_target_: <module>.<class>, _call_: false}``."""

    _tokenizer: Any = field(default=None, init=False, repr=False, compare=False)

    @staticmethod
    def upgrade_cfg_dict(section: dict) -> dict:
        """Load older GPT-union and SFT config schemas without restoring unused fields."""
        return upgrade_legacy_dataset_section(section)

    def validate(self) -> None:
        """Check the loader settings and the class / config agreement; no mutation.

        Megatron Core's checks that need no tokenizer (``validate_without_tokenizer()``: the blend /
        split rules, the GPT booleans, the FIM rates and tokens) run here too, so a YAML or Python
        section fails at ``cfg.validate()``, before runtime initialization; the checks that need the
        tokenizer run in ``bind_tokenizer()`` and in the builder. Inter-document masking with the
        dataloader attention mask is rejected here (the CLI normalizes the pair away).
        """
        self.dataloader.validate()
        if isinstance(self.dataset, DatasetConfig):
            self.dataset.validate()
            if self.dataset_type is not None:
                raise ValueError(
                    "Custom dataset builders do not use data.dataset_type; leave it unset."
                )
            loader_type = self.dataloader.dataloader_type or "single"
            if loader_type not in self.dataset.allowed_dataloader_types:
                raise ValueError(
                    f"{type(self.dataset).__name__} with these packing settings requires "
                    f"dataloader_type in {self.dataset.allowed_dataloader_types}, got {loader_type!r}."
                )
            if self.dataset.requires_drop_last and not self.dataloader.drop_last:
                raise ValueError(
                    "This dataset's distributed routing requires dataloader.drop_last=True."
                )
            return
        if self.dataset is not None:
            self.dataset.validate_without_tokenizer()
            if (
                isinstance(self.dataset, GPTDatasetConfig)
                and self.dataset.inter_document_masking
                and self.dataset.create_attention_mask
            ):
                raise ValueError(
                    "data.dataset.inter_document_masking=True needs create_attention_mask=False: "
                    "the dataset omits the attention mask under inter-document masking, and a "
                    "batch path told to expect one waits for a broadcast that never comes "
                    "(validate_args clears the flag for --dataloader-inter-document-masking; a "
                    "Python or YAML section sets it explicitly)."
                )
        resolve_dataset_class(self.dataset, self.dataset_type)

    def finalize(self) -> None:
        """Apply the loader defaults and commit the resolved dataset class (idempotent)."""
        self.dataloader.finalize()
        if isinstance(self.dataset, DatasetConfig):
            self.dataset.finalize()
        elif self.dataset is not None:
            self.dataset_type = resolve_dataset_class(self.dataset, self.dataset_type)

    def bind_tokenizer(self, tokenizer: Any) -> None:
        """Bind the run's tokenizer to the dataset config and run Megatron Core's ``validate()``.

        The step between ``finalize()`` and the first build: ``initialize_runtime_services`` does it
        once the tokenizer exists. Idempotent for the same tokenizer; another tokenizer is an error
        (the datasets built from this config share it by reference: build a new config for a
        differently configured run). Nothing happens for a loader-only section.
        """
        if self.dataset is None:
            return
        if tokenizer is None:
            raise ValueError("bind_tokenizer() needs a tokenizer.")
        if isinstance(self.dataset, DatasetConfig):
            if self._tokenizer is not None and self._tokenizer is not tokenizer:
                raise RuntimeError("cfg.data is already bound to another tokenizer.")
            self._tokenizer = tokenizer
            self.dataset.validate()
            return
        if self.dataset.tokenizer is None:
            self.dataset.tokenizer = tokenizer
        elif self.dataset.tokenizer is not tokenizer:
            raise RuntimeError(
                "cfg.data.dataset is already bound to another tokenizer; build a new config for a "
                "differently configured run."
            )
        self.dataset.validate()

    def builder_inputs(self) -> tuple[type, BlendedMegatronDatasetConfig, bool]:
        """``(dataset class, dataset config with its tokenizer, is_packed_sequence)`` for the
        builder."""
        if self.dataset is None or self.dataset_type is None:
            raise ValueError(
                "cfg.data carries no dataset to build: construct the container with "
                "data_cfg=gpt_data_config_from_args(args) and finalize it."
            )
        if self.dataset.tokenizer is None:
            raise RuntimeError(
                "cfg.data.dataset has no tokenizer bound: initialize_megatron() with "
                "build_tokenizer=True binds the run's tokenizer, or call "
                "cfg.data.bind_tokenizer(tokenizer)."
            )
        return self.dataset_type, self.dataset, is_packed_sequence(self.dataset_type, self.dataset)

    def _family(self) -> str | None:
        """The family of the dataset class the section entails (resolved read-only, nothing is
        committed); None for a loader-only section."""
        if self.dataset is None:
            return None
        if isinstance(self.dataset, DatasetConfig):
            return "sft" if self.dataset.is_sft else "custom"
        family, _mock = dataset_family_from_type(
            resolve_dataset_class(self.dataset, self.dataset_type)
        )
        return family

    def is_sft(self) -> bool:
        """The SFT family exactly (``SFTDataset`` / ``MockSFTDataset``); the loss reductions key on
        it. Derived from the dataset class, so a mock dataset and its real counterpart agree; False
        for a loader-only section."""
        return self._family() == "sft"

    def has_cu_seqlens(self) -> bool:
        """``get_batch``'s formula: SFT samples and inter-document masking carry ``cu_seqlens``.
        Read from the section on every rank before any sample is seen: tensor-parallel ranks other
        than the source receive the batch by broadcast and the middle pipeline stages build only the
        packed metadata, so neither can find out from a sample. False for a loader-only section."""
        dataset = self.dataset
        if isinstance(dataset, DatasetConfig):
            return dataset.has_cu_seqlens
        return isinstance(dataset, SFTDatasetConfig) or (
            isinstance(dataset, GPTDatasetConfig) and dataset.inter_document_masking
        )

    def use_per_sequence_balancing(self) -> bool:
        """``get_batch``'s formula: inter-document masking balances the context-parallel split per
        sequence, SFT does not. False for a loader-only section."""
        dataset = self.dataset
        if isinstance(dataset, DatasetConfig):
            return False
        return isinstance(dataset, GPTDatasetConfig) and dataset.inter_document_masking

    def creates_attention_mask(self) -> bool:
        """Whether this dataset emits the explicit attention-mask tensor for TP broadcast."""
        if isinstance(self.dataset, DatasetConfig):
            return self.dataset.creates_attention_mask
        return isinstance(self.dataset, GPTDatasetConfig) and self.dataset.create_attention_mask

    def yields_unpacked_samples(self) -> bool:
        """The dataset emits one variable-length sample dict per item for an upstream packing
        scheduler (the varlen family without SBHD validation), so the loader keeps the list as is
        (the identity collate). ``False`` for every other family and for a loader-only section:
        SFT samples are packed (``is_packed_sequence``) but fixed-width, and go through the
        default collate."""
        if isinstance(self.dataset, DatasetConfig):
            return self.dataset.yields_unpacked_samples
        return (
            isinstance(self.dataset, VarlenDatasetConfig)
            and not self.dataset.varlen_sbhd_validation
        )

    def to_cfg_dict(self) -> dict[str, Any]:
        """Serialize the section.

        The dataset config is written with every constructor field except the tokenizer and the
        fields other sections own (``CONTAINER_WRITTEN_FIELDS``, recorded once, in their owning
        sections); Megatron Core's derived values (``mock``, ``split_matrix``, ``token_dtype_code``)
        are read-only properties, not fields, and are never written.
        """
        dataset = None
        if self.dataset is not None:
            cls = type(self.dataset)
            dataset = {"_target_": f"{cls.__module__}.{cls.__qualname__}"}
            for f in fields(self.dataset):
                if not f.init or f.name == "tokenizer" or f.name in CONTAINER_WRITTEN_FIELDS:
                    continue
                dataset[f.name] = serialize_value(getattr(self.dataset, f.name))
        return {
            "_target_": f"{type(self).__module__}.{type(self).__qualname__}",
            "dataset": dataset,
            "dataloader": serialize_value(self.dataloader),
            "dataset_type": serialize_value(self.dataset_type),
        }
