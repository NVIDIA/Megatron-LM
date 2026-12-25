# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/53c20f81cb575f19af34ff0ae1749fb13b07999b/tests/unit_tests/models/common/test_model_base.py
# Source license: Apache-2.0.

import copy
from collections.abc import Callable
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import ClassVar

import pytest
import torch

from megatron.bridge import AutoBridge
from megatron.bridge.hf_pretrained.causal_lm import PreTrainedCausalLM
from megatron.bridge.models.common.base import ModelConfig
from megatron.bridge.models.common.hybrid.model_config import BridgeHybridModelConfig
from megatron.bridge.models.common.transformer_config import TransformerConfig
from megatron.bridge.models.qwen.qwen35.modeling.model_config import Qwen35HybridModelConfig
from megatron.core.distributed import DistributedDataParallelConfig
from megatron.training.config.instantiate_utils import InstantiationException
from megatron.training.models import dist_utils
from megatron.training.models.base import ModelBuilder, compose_hooks


@dataclass
class DummyModelConfig(ModelConfig):
    builder: ClassVar[str] = ""
    value: int = 42
    name: str = "test"


class DummyModelBuilder(ModelBuilder):
    def build_model(self, pg_collection, pre_process=None, post_process=None, vp_stage=None):
        return None

    def build_distributed_models(self, pg_collection, **kwargs):
        return []


DummyModelConfig.builder = f"{DummyModelBuilder.__module__}.DummyModelBuilder"


@dataclass
class DummySubConfig:
    x: int = 1
    y: str = "sub"


@dataclass
class DummyDerivedSubConfig:
    value: int = 1
    derived: int = field(init=False, default=2)


def dummy_callable() -> None:
    """Placeholder callable used as a field default in DummyNestedModelConfig."""


@pytest.mark.parametrize("config_cls", [Qwen35HybridModelConfig, BridgeHybridModelConfig])
def test_deepcopy_preserves_model_fields_and_shared_process_groups(config_cls):
    config = config_cls(
        transformer=TransformerConfig(num_layers=2, hidden_size=16, num_attention_heads=2),
        seq_length=64,
        vocab_size=128,
    )
    config.pre_wrap_hooks.append(dummy_callable)
    config.transformer._pg_collection = object()

    copied = copy.deepcopy(config)

    assert type(copied) is config_cls
    assert copied.seq_length == 64
    assert copied.vocab_size == 128
    assert copied.transformer is not config.transformer
    assert copied.transformer._pg_collection is config.transformer._pg_collection
    assert copied.pre_wrap_hooks == [dummy_callable]
    assert copied.pre_wrap_hooks is not config.pre_wrap_hooks
    copied.hidden_size = 32
    assert config.hidden_size == 16


@dataclass
class DummyNestedModelConfig(ModelConfig):
    builder: ClassVar[str] = ""
    sub: DummySubConfig = field(default_factory=DummySubConfig)
    fn_field: Callable = dummy_callable
    extra: int = 0


DummyNestedModelConfig.builder = f"{DummyModelBuilder.__module__}.DummyModelBuilder"


@dataclass
class DummyDerivedModelConfig(ModelConfig):
    builder: ClassVar[str] = ""
    sub: DummyDerivedSubConfig = field(default_factory=DummyDerivedSubConfig)


DummyDerivedModelConfig.builder = f"{DummyModelBuilder.__module__}.DummyModelBuilder"


def test_model_config_get_builder_cls_uses_validated_target() -> None:
    cfg = DummyModelConfig()

    assert cfg.get_builder_cls() is DummyModelBuilder


@pytest.mark.parametrize("fn_field", [dummy_callable, torch.nn.functional.relu])
def test_model_config_from_dict_round_trips_nested_config(fn_field: Callable[..., object]) -> None:
    original = DummyNestedModelConfig(
        sub=DummySubConfig(x=7, y="nested"), fn_field=fn_field, extra=99
    )

    cfg = ModelConfig.from_dict(original.as_dict())

    assert isinstance(cfg, DummyNestedModelConfig)
    assert cfg.extra == 99
    assert isinstance(cfg.sub, DummySubConfig)
    assert cfg.sub.x == 7
    assert cfg.sub.y == "nested"
    assert cfg.fn_field is fn_field


def test_model_config_from_dict_ignores_non_init_derived_fields() -> None:
    original = DummyDerivedModelConfig(sub=DummyDerivedSubConfig(value=7))

    cfg = ModelConfig.from_dict(original.as_dict())

    assert isinstance(cfg, DummyDerivedModelConfig)
    assert cfg.sub.value == 7
    assert cfg.sub.derived == 2


def test_model_config_from_dict_rejects_disallowed_target() -> None:
    data = DummyNestedModelConfig().as_dict()
    data["sub"] = {"_target_": "os.system"}

    with pytest.raises(InstantiationException, match="not in the allowlist"):
        ModelConfig.from_dict(data)


def test_model_config_from_dict_rejects_disallowed_builder() -> None:
    data = DummyModelConfig().as_dict()
    data["_builder_"] = "os.system"

    with pytest.raises(InstantiationException, match="not in the allowlist"):
        ModelConfig.from_dict(data)


def test_compose_hooks_preserves_order() -> None:
    call_log = []

    def first(value):
        call_log.append("first")
        return value + 1

    def second(value):
        call_log.append("second")
        return value * 2

    assert compose_hooks([first, second])(3) == 8
    assert call_log == ["first", "second"]


def test_get_model_loads_meta_weights_after_mfsdp_v2_materialization(monkeypatch):
    config = BridgeHybridModelConfig(
        transformer=TransformerConfig(
            num_layers=1, hidden_size=8, num_attention_heads=1, init_model_with_meta_device=True
        ),
        hybrid_layer_pattern="*",
        vocab_size=8,
    )

    def build_stages(*args):
        stage = torch.nn.Linear(2, 2, bias=False)
        stage.config = config.transformer
        return [stage]

    def materialize(stages, *args, use_megatron_fsdp, **kwargs):
        assert use_megatron_fsdp and stages[0].weight.is_meta
        return [stages[0].to_empty(device="cpu")]

    def load_weights(source, stages):
        assert not stages[0].weight.is_meta
        stages[0].weight.detach().fill_(3)
        return stages

    monkeypatch.setattr(dist_utils, "build_virtual_pipeline_stages", build_stages)
    monkeypatch.setattr(
        dist_utils, "prepare_existing_model_chunks_for_distributed_training", materialize
    )
    importer = SimpleNamespace(load_weights_hf_to_megatron=load_weights)
    monkeypatch.setattr(AutoBridge, "_model_bridge", property(lambda self: importer))
    bridge = AutoBridge(PreTrainedCausalLM())
    [model] = bridge.get_model(
        config,
        pg_collection=object(),
        use_megatron_fsdp=True,
        ddp_config=DistributedDataParallelConfig(megatron_fsdp_version=2),
    )
    torch.testing.assert_close(model.weight, torch.full((2, 2), 3.0))
    assert not config.pre_wrap_hooks and not config.post_wrap_hooks
