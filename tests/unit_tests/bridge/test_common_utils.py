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

import pytest
import torch

from megatron.bridge.utils.common import hook_hf_module_setattr_for_tp_grad_sync

pytestmark = pytest.mark.unit


def test_tp_grad_sync_marks_every_existing_parameter():
    module = torch.nn.Sequential(
        torch.nn.Linear(2, 3), torch.nn.Sequential(torch.nn.Linear(3, 2, bias=False))
    )

    assert hook_hf_module_setattr_for_tp_grad_sync(module) is module

    params = list(module.parameters())
    assert len(params) == 3
    assert all(param.average_gradients_across_tp_domain is True for param in params)


def test_tp_grad_sync_leaves_module_attributes_untouched():
    module = torch.nn.Linear(2, 2)
    attributes = set(vars(module))

    hook_hf_module_setattr_for_tp_grad_sync(module)

    assert set(vars(module)) == attributes


def test_tp_grad_sync_accepts_none():
    assert hook_hf_module_setattr_for_tp_grad_sync(None) is None
