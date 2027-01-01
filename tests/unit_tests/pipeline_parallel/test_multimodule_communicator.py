# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.

import logging
import os
import sys
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
from packaging import version

from megatron.core import parallel_state
from megatron.core.hyper_comm_grid import HyperCommGrid
from megatron.core.model_parallel_config import ModelParallelConfig
from megatron.core.models.mimo.model.base import MimoModel
from megatron.core.pipeline_parallel.multimodule_communicator import (
    MultiModulePipelineCommunicator,
    RankModuleInfo,
)
from tests.unit_tests.pipeline_parallel.test_bridge_communicator import (
    _avg_params,
    _create_transformer_block,
    _get_pg_collection_from_grid,
    create_hypercomm_grid,
    destroy_all_grids,
    get_transformer_block_and_grid,
)
from tests.unit_tests.test_utilities import Utils


def test_unknown_bridge_comm_dtype_source_is_rejected():
    """Dtype overrides must name a module present in the module-grid mapping."""

    with pytest.raises(
        ValueError, match="bridge_comm_dtypes contains modules absent from module_to_grid_map"
    ):
        MultiModulePipelineCommunicator(
            module_to_grid_map={'llm': object()},
            topology={'llm': []},
            config=ModelParallelConfig(pipeline_dtype=torch.float32),
            bridge_comm_dtypes={'unknown_encoder': torch.bfloat16},
        )


@patch.object(dist, "get_rank", lambda: 0)
def _receive_fanout_grads(method, **bridges_by_module):
    communicator = MultiModulePipelineCommunicator({}, {}, ModelParallelConfig())
    communicator.rank_module_map = {
        name: RankModuleInfo(
            pp_rank=0,
            pp_size=1,
            p2p_communicator=None,
            bridge_comms_as_src_module=bridges,
            bridge_comms_as_dest_module=[],
        )
        for name, bridges in bridges_by_module.items()
    }
    if method == "recv_backward":
        return communicator.recv_backward()["encoder"]
    outputs = {name: torch.ones(2, 3) for name in bridges_by_module}
    return communicator.send_forward_recv_backward(outputs)["encoder"]


@pytest.mark.parametrize("method", ["recv_backward", "send_forward_recv_backward"])
@pytest.mark.parametrize(
    "values, expected",
    [([2, 3], 5), ([2, None], 2), ([None, 3], 3), ([None, None], None), ([2], 2)],
)
def test_fanout_backward(method, values, expected):
    """Combine outgoing gradients without modifying bridge buffers or copying a lone tensor."""
    grads = [torch.full((2, 3), float(v)) if v is not None else None for v in values]
    bridges = [Mock(**{f"{method}.return_value": grad}) for grad in grads]
    actual = _receive_fanout_grads(method, encoder=bridges)
    if expected is None:
        assert actual is None
    else:
        torch.testing.assert_close(actual, torch.full((2, 3), float(expected)))
    tensors = [grad for grad in grads if grad is not None]
    if len(tensors) == 1:
        assert actual is tensors[0]
    for grad, value in zip(grads, values):
        if grad is not None:
            torch.testing.assert_close(grad, torch.full_like(grad, value))


@pytest.mark.parametrize("method", ["recv_backward", "send_forward_recv_backward"])
def test_fanout_backward_rejects_broadcasting(method):
    """Finish all exchanges before reporting a broadcastable shape mismatch."""
    bridges = [Mock(**{f"{method}.return_value": torch.ones(n, 3)}) for n in (2, 1, 2, 2)]
    with pytest.raises(ValueError, match="Mismatched gradient shapes.*encoder"):
        _receive_fanout_grads(method, encoder=bridges[:3], other=bridges[3:])
    for bridge in bridges:
        getattr(bridge, method).assert_called_once()


def test_fanout_rejects_shared_receiver_rank(monkeypatch):
    """Two heads on one receiver would send the same source-keyed gradient twice."""
    monkeypatch.setenv("WORLD_SIZE", "2")
    encoder = HyperCommGrid([1, 1, 1], ["tp", "pp", "dp"])
    heads = HyperCommGrid([1, 1, 1], ["tp", "pp", "dp"], rank_offset=1)
    with pytest.raises(ValueError, match="rank 1.*encoder"):
        MultiModulePipelineCommunicator(
            {"encoder": encoder, "head_a": heads, "head_b": heads},
            topology={"encoder": ["head_a", "head_b"], "head_a": [], "head_b": []},
            config=ModelParallelConfig(),
        )


class TestMultiModulePipelineCommunicator:

    @classmethod
    def setup_class(cls):
        """Set up distributed environment for the entire test class."""
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")
        if torch.cuda.is_available():
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

        world_size = dist.get_world_size()
        if world_size != 8:
            pytest.skip(
                f"These tests require 8 GPUs, but only {world_size} are available.",
                allow_module_level=True,
            )

    def teardown_class(cls):
        Utils.destroy_model_parallel()

    def teardown_method(self):
        destroy_all_grids()

    def test_multimodule_communicator_init(self):
        """Test MultiModulePipelineCommunicator initialization."""

        # Create process group grids for each module
        image_encoder_grid = create_hypercomm_grid(offset=0, tp=1, cp=1, pp=1, dp=1)
        audio_encoder_grid = create_hypercomm_grid(offset=1, tp=1, cp=1, pp=1, dp=1)
        llm_grid = create_hypercomm_grid(offset=2, tp=2, cp=1, pp=2, dp=1)
        generator_grid = create_hypercomm_grid(offset=6, tp=2, cp=1, pp=1, dp=1)

        # Define module-grid mapping
        module_to_grid_map = {
            'image_encoder': image_encoder_grid,
            'audio_encoder': audio_encoder_grid,
            'llm': llm_grid,
            'generator': generator_grid,
        }
        # Define module computation topology
        topology = {
            'image_encoder': ['llm'],
            'audio_encoder': ['llm'],
            'llm': ['generator'],
            'generator': [],
        }
        config = ModelParallelConfig(bf16=True, pipeline_dtype=torch.float32)
        # Initialize communicator
        mllm_comm = MultiModulePipelineCommunicator(
            module_to_grid_map,
            topology,
            config,
            bridge_comm_dtypes={'image_encoder': torch.bfloat16},
        )
        # Test attributes match expectations
        assert mllm_comm.module_to_grid_map == module_to_grid_map
        assert mllm_comm.topology == topology
        assert mllm_comm.config == config
        assert mllm_comm.current_rank == dist.get_rank()
        assert mllm_comm.bridge_comm_dtypes == {'image_encoder': torch.bfloat16}
        assert {bridge.src_module_name: bridge.comm_dtype for bridge in mllm_comm.bridge_comms} == {
            'image_encoder': torch.bfloat16,
            'audio_encoder': config.pipeline_dtype,
            'llm': config.pipeline_dtype,
        }

        for module_name, rank_module_info in mllm_comm.rank_module_map.items():
            assert mllm_comm.is_module_pp_first_stage(module_name) == (
                rank_module_info.pp_rank == 0
            )

    def test_bf16_bridge_to_fp32_mimo_merge_forward_backward(self):
        """Keep bridge traffic BF16 and promote only at the FP32 language merge."""

        encoder_grid = create_hypercomm_grid(offset=0, tp=1, cp=1, pp=1, dp=4)
        llm_grid = create_hypercomm_grid(offset=4, tp=1, cp=1, pp=1, dp=4)
        communicator = MultiModulePipelineCommunicator(
            module_to_grid_map={'image_encoder': encoder_grid, 'llm': llm_grid},
            topology={'image_encoder': ['llm'], 'llm': []},
            config=ModelParallelConfig(bf16=True, pipeline_dtype=torch.float32),
            module_output_ndim={'image_encoder': 2},
            bridge_comm_dtypes={'image_encoder': torch.bfloat16},
        )

        hidden_size = 8
        source_activation = None
        source_gradient = None
        received_activation = None
        combined_embeddings = None
        merge_gradient = None

        if communicator.is_current_rank_in_grid(encoder_grid):
            source_activation = torch.full(
                (1, hidden_size),
                float(dist.get_rank() + 1),
                device='cuda',
                dtype=torch.bfloat16,
                requires_grad=True,
            )
            communicator.send_forward({'image_encoder': source_activation})
            source_gradient = communicator.recv_backward()['image_encoder']
            source_activation.backward(source_gradient)
        else:
            # Pipeline communication is an explicit autograd boundary; the schedule sends the
            # locally computed input gradient backward through the communicator.
            received_activation = (
                communicator.recv_forward()['image_encoder'].detach().requires_grad_(True)
            )
            mimo_model = MimoModel.__new__(MimoModel)
            text_embeddings = torch.full(
                (2, hidden_size), 0.25, device='cuda', dtype=torch.float32, requires_grad=True
            )
            input_ids = torch.tensor([[100, 50, 101]], device='cuda')
            combined_embeddings = mimo_model.align_embeddings_by_token_positions(
                modality_embeddings={'text': text_embeddings, 'image_encoder': received_activation},
                input_ids=input_ids,
                special_token_ids={'image_encoder': 50},
                modality_token_indices={
                    'text': torch.tensor([0, 2], device='cuda'),
                    'image_encoder': torch.tensor([1], device='cuda'),
                },
            )
            (merge_gradient,) = torch.autograd.grad(
                combined_embeddings.square().sum(), received_activation
            )
            communicator.send_backward({'image_encoder': merge_gradient})

        dist.barrier()

        if source_activation is not None:
            assert source_gradient is not None
            assert source_gradient.dtype is torch.bfloat16
            assert source_activation.grad is not None
            assert source_activation.grad.dtype is torch.bfloat16
            torch.testing.assert_close(source_activation.grad, 2 * source_activation.detach())
        else:
            assert received_activation is not None
            assert received_activation.dtype is torch.bfloat16
            assert combined_embeddings is not None
            assert combined_embeddings.dtype is torch.float32
            assert merge_gradient is not None
            assert merge_gradient.dtype is torch.bfloat16
            torch.testing.assert_close(merge_gradient, 2 * received_activation.detach())

    def test_frozen_fanout_with_colocated_heads(self):
        """Both heads can train on the same activation without sending a gradient back."""
        encoder = create_hypercomm_grid(offset=0, dp=4)
        heads = create_hypercomm_grid(offset=4, dp=4)
        communicator = MultiModulePipelineCommunicator(
            {"encoder": encoder, "head_a": heads, "head_b": heads},
            topology={"encoder": ["head_a", "head_b"], "head_a": [], "head_b": []},
            config=ModelParallelConfig(pipeline_dtype=torch.float32),
            bridge_requires_backward={"encoder": False},
        )
        if communicator.is_pp_first_stage:
            first = torch.ones(1, 1, 1, device="cuda")
            communicator.send_forward({"encoder": first})
            for value in (2, 3):
                grads = communicator.send_forward_recv_backward({"encoder": first * value})
                assert grads["encoder"] is None
            assert communicator.recv_backward()["encoder"] is None
        else:
            weights = [torch.ones((), device="cuda", requires_grad=True) for _ in range(2)]
            inputs = communicator.recv_forward()
            for step in range(3):
                sum(weight * inputs["encoder"].sum() for weight in weights).backward()
                if step < 2:
                    inputs = communicator.send_backward_recv_forward({"encoder": None})
            communicator.send_backward({"encoder": None})
            for weight in weights:
                assert weight.grad.item() == 6

    @pytest.mark.parametrize(
        "sample_shape, dtype", [((3, 4), torch.float32), ((4,), torch.bfloat16)]
    )
    def test_fanout_backward_1f1b(self, sample_shape, dtype):
        """Restore each rank's unequal row counts in steady state and cooldown."""
        grids = {
            "encoder": create_hypercomm_grid(offset=0, tp=1, dp=2),
            "head_a": create_hypercomm_grid(offset=2, tp=2, dp=1),
            "head_b": create_hypercomm_grid(offset=4, tp=2, dp=2),
        }
        communicator = MultiModulePipelineCommunicator(
            grids,
            topology={"encoder": ["head_a", "head_b"], "head_a": [], "head_b": []},
            config=ModelParallelConfig(pipeline_dtype=torch.float32),
            module_output_ndim={"encoder": 1 + len(sample_shape)},
            bridge_comm_dtypes={"encoder": dtype},
        )
        if communicator.is_pp_first_stage:
            rank = dist.get_rank()
            # Keep two different splits in flight so the backward pass must use FIFO order.
            rows = (2, 4) if rank == 0 else (4, 2)
            first = torch.full((rows[0], *sample_shape), rank + 1, device="cuda", dtype=dtype)
            second = torch.full((rows[1], *sample_shape), rank + 3, device="cuda", dtype=dtype)
            third = first + 4
            communicator.send_forward({"encoder": first})
            communicator.send_forward({"encoder": second})
            steady = communicator.send_forward_recv_backward({"encoder": third})["encoder"]
            cooldown = [communicator.recv_backward()["encoder"] for _ in range(2)]

            torch.testing.assert_close(steady, first * 5, rtol=0, atol=0)
            torch.testing.assert_close(cooldown[0], second * 5, rtol=0, atol=0)
            torch.testing.assert_close(cooldown[1], third * 5, rtol=0, atol=0)
        else:
            head = next(iter(communicator.rank_module_map))
            scale = {"head_a": 2, "head_b": 3}[head]

            first = communicator.recv_forward()["encoder"]
            second = communicator.recv_forward()["encoder"]
            third = communicator.send_backward_recv_forward({"encoder": first.detach() * scale})
            communicator.send_backward({"encoder": second.detach() * scale})
            communicator.send_backward({"encoder": third["encoder"].detach() * scale})

    def test_three_way_fanout_encoder_gradient(self):
        """Compare the encoder weight gradient with all three losses on a single GPU."""
        scales = {"head_a": 1, "head_b": 2, "head_c": 4}
        grids = {
            name: create_hypercomm_grid(offset=2 * i, dp=2)
            for i, name in enumerate(["encoder", *scales])
        }
        communicator = MultiModulePipelineCommunicator(
            grids,
            topology={"encoder": list(scales), **{head: [] for head in scales}},
            config=ModelParallelConfig(pipeline_dtype=torch.float32),
        )

        if communicator.is_pp_first_stage:
            encoder = torch.nn.Linear(2, 2, bias=False, device="cuda")
            torch.nn.init.ones_(encoder.weight)
            inputs = torch.tensor([[[1.0, 2.0]]], device="cuda") + dist.get_rank()
            output = encoder(inputs)
            communicator.send_forward({"encoder": output})
            output.backward(communicator.recv_backward()["encoder"])

            reference = encoder(inputs)
            loss = sum(scale * reference.square().sum() for scale in scales.values())
            (expected,) = torch.autograd.grad(loss, encoder.weight)
            torch.testing.assert_close(encoder.weight.grad, expected, rtol=0, atol=0)
        else:
            head = next(iter(communicator.rank_module_map))
            activation = communicator.recv_forward()["encoder"].detach().requires_grad_(True)
            loss = scales[head] * activation.square().sum()
            (grad,) = torch.autograd.grad(loss, activation)
            communicator.send_backward({"encoder": grad})

    def test_compute_total_pipeline_stages(self):
        """Test compute_total_pipeline_stages for overall chain and until specific ranks."""

        # Create process group grids for each module
        image_encoder_grid = create_hypercomm_grid(offset=0, tp=1, cp=1, pp=1, dp=1)
        audio_encoder_grid = create_hypercomm_grid(offset=1, tp=1, cp=1, pp=1, dp=1)
        llm_grid = create_hypercomm_grid(offset=2, tp=2, cp=1, pp=2, dp=1)
        generator_grid = create_hypercomm_grid(offset=6, tp=1, cp=1, pp=1, dp=2)

        # Define module-grid mapping and topology
        module_to_grid_map = {
            'image_encoder': image_encoder_grid,
            'audio_encoder': audio_encoder_grid,
            'llm': llm_grid,
            'generator': generator_grid,
        }
        topology = {
            'image_encoder': ['llm'],
            'audio_encoder': ['llm'],
            'llm': ['generator'],
            'generator': [],
        }

        # Overall total pipeline stages: max(1,1) + 2 + 1 = 4
        total = MultiModulePipelineCommunicator.compute_total_pipeline_stages(
            topology, module_to_grid_map
        )
        assert total == 4

        llm_pp_rank = MultiModulePipelineCommunicator.compute_total_pipeline_stages(
            topology, module_to_grid_map, rank=2, module_name='llm'
        )
        assert llm_pp_rank == 2

    def test_send_forward_recv_forward(self):
        """Test send_forward and recv_forward operations."""
        if not dist.is_initialized():
            pytest.skip("Distributed not initialized")

        # Create process group grids for each module
        image_encoder_grid = create_hypercomm_grid(offset=0, tp=1, cp=1, pp=1, dp=1)
        audio_encoder_grid = create_hypercomm_grid(offset=1, tp=1, cp=1, pp=1, dp=1)
        llm_grid = create_hypercomm_grid(offset=2, tp=2, cp=1, pp=2, dp=1)
        generator_grid = create_hypercomm_grid(offset=6, tp=1, cp=1, pp=1, dp=2)

        # Set up module-grid mapping and topology
        module_to_grid_map = {
            'image_encoder': image_encoder_grid,
            'audio_encoder': audio_encoder_grid,
            'llm': llm_grid,
            'generator': generator_grid,
        }
        topology = {
            'image_encoder': ['llm'],
            'audio_encoder': ['llm'],
            'llm': ['generator'],
            'generator': [],
        }
        config = ModelParallelConfig(pipeline_dtype=torch.float)
        mllm_comm = MultiModulePipelineCommunicator(module_to_grid_map, topology, config)

        # Simulate forward communication for each module
        if mllm_comm.is_current_rank_in_grid(image_encoder_grid):
            # Image encoder sends output forward
            output_dict = {'image_encoder': torch.randn(2, 8, 128).cuda()}
            mllm_comm.send_forward(output_dict)
        if mllm_comm.is_current_rank_in_grid(audio_encoder_grid):
            # Audio encoder sends output forward
            output_dict = {'audio_encoder': torch.randn(2, 16, 128).cuda()}
            mllm_comm.send_forward(output_dict)
        if mllm_comm.is_current_rank_in_grid(llm_grid):
            output_dict = {'llm': torch.randn(2, 32, 128).cuda()}
            if dist.get_rank() == 2 or dist.get_rank() == 3:
                # LLM stage receives both image and audio outputs
                input_dict = mllm_comm.recv_forward()
                assert input_dict['image_encoder'].shape == (2, 8, 128)
                assert input_dict['audio_encoder'].shape == (2, 16, 128)
                mllm_comm.send_forward(output_dict)
            else:
                # LLM stage receives concatenated LLM outputs
                input_dict = mllm_comm.recv_forward(tensor_shape=(2, 32, 128))
                assert input_dict['llm'].shape == (2, 32, 128)
                mllm_comm.send_forward(output_dict)
        if mllm_comm.is_current_rank_in_grid(generator_grid):
            # Generator module receives final LLM output
            input_dict = mllm_comm.recv_forward()
            assert input_dict['llm'].shape == (1, 32, 128)

    def test_send_forward_recv_forward_with_different_pp_size(self):
        """Test for the case when pp(image_encoder) != pp(audio_encoder)."""
        if not dist.is_initialized():
            pytest.skip("Distributed not initialized")

        # Create process group grids for each module
        image_encoder_grid = create_hypercomm_grid(offset=0, tp=1, cp=1, pp=2, dp=1)
        audio_encoder_grid = create_hypercomm_grid(offset=2, tp=2, cp=1, pp=1, dp=1)
        llm_grid = create_hypercomm_grid(offset=4, tp=1, cp=1, pp=4, dp=1)

        # Set up module-grid mapping and topology
        module_to_grid_map = {
            'image_encoder': image_encoder_grid,
            'audio_encoder': audio_encoder_grid,
            'llm': llm_grid,
        }
        topology = {'image_encoder': ['llm'], 'audio_encoder': ['llm'], 'llm': []}
        config = ModelParallelConfig(pipeline_dtype=torch.float)
        mllm_comm = MultiModulePipelineCommunicator(module_to_grid_map, topology, config)

        # Simulate forward communication for each module
        if mllm_comm.is_current_rank_in_grid(image_encoder_grid):
            output_dict = {'image_encoder': torch.randn(2, 8, 128).cuda()}
            if dist.get_rank() == 0:
                # Image encoder sends output forward
                mllm_comm.send_forward(output_dict)
            else:
                # Image stage receives image outputs
                input_dict = mllm_comm.recv_forward(tensor_shape=(2, 8, 128))
                assert input_dict['image_encoder'].shape == (2, 8, 128)
                mllm_comm.send_forward(output_dict)
        if mllm_comm.is_current_rank_in_grid(audio_encoder_grid):
            # Audio encoder sends output forward
            output_dict = {'audio_encoder': torch.randn(2, 16, 128).cuda()}
            mllm_comm.send_forward(output_dict)
        if mllm_comm.is_current_rank_in_grid(llm_grid):
            output_dict = {'llm': torch.randn(2, 32, 128).cuda()}
            if dist.get_rank() == 4:
                # LLM stage receives both image and audio outputs
                input_dict = mllm_comm.recv_forward()
                assert input_dict['image_encoder'].shape == (2, 8, 128)
                assert input_dict['audio_encoder'].shape == (2, 16, 128)
                mllm_comm.send_forward(output_dict)
            elif dist.get_rank() == 5 or dist.get_rank() == 6:
                # LLM stage receives concatenated LLM outputs
                input_dict = mllm_comm.recv_forward(tensor_shape=(2, 32, 128))
                assert input_dict['llm'].shape == (2, 32, 128)
                mllm_comm.send_forward(output_dict)
            elif dist.get_rank() == 7:
                # LLM stage receives concatenated LLM outputs
                input_dict = mllm_comm.recv_forward(tensor_shape=(2, 32, 128))
                assert input_dict['llm'].shape == (2, 32, 128)

    def test_send_backward_recv_backward(self):
        """Test send_backward and recv_backward operations."""
        if not dist.is_initialized():
            pytest.skip("Distributed not initialized")

        # Create process group grids for each module
        image_encoder_grid = create_hypercomm_grid(offset=0, tp=1, cp=1, pp=1, dp=1)
        audio_encoder_grid = create_hypercomm_grid(offset=1, tp=1, cp=1, pp=1, dp=1)
        llm_grid = create_hypercomm_grid(offset=2, tp=2, cp=1, pp=2, dp=1)
        generator_grid = create_hypercomm_grid(offset=6, tp=1, cp=1, pp=1, dp=2)

        # Set up module-grid mapping and topology
        module_to_grid_map = {
            'image_encoder': image_encoder_grid,
            'audio_encoder': audio_encoder_grid,
            'llm': llm_grid,
            'generator': generator_grid,
        }
        topology = {
            'image_encoder': ['llm'],
            'audio_encoder': ['llm'],
            'llm': ['generator'],
            'generator': [],
        }
        config = ModelParallelConfig(pipeline_dtype=torch.float)
        mllm_comm = MultiModulePipelineCommunicator(module_to_grid_map, topology, config)

        # Simulate backward communication for each module
        if mllm_comm.is_current_rank_in_grid(generator_grid):
            # Generator sends gradient backward
            grad_dict = {'llm': torch.randn(1, 32, 128).cuda()}
            mllm_comm.send_backward(grad_dict)
        if mllm_comm.is_current_rank_in_grid(llm_grid):
            if dist.get_rank() == 4 or dist.get_rank() == 5:
                # LLM receives expanded gradient and sends backward
                received_grad = mllm_comm.recv_backward()
                assert received_grad['llm'].shape == (2, 32, 128)
                grad_dict = {'llm': torch.randn(2, 32, 128).cuda()}
                mllm_comm.send_backward(grad_dict)
            else:
                # LLM receives gradient and sends backward to both image/audio encoders
                received_grad = mllm_comm.recv_backward(tensor_shape=(2, 32, 128))
                assert received_grad['llm'].shape == (2, 32, 128)
                grad_dict = {
                    'image_encoder': torch.randn(2, 8, 128).cuda(),
                    'audio_encoder': torch.randn(2, 16, 128).cuda(),
                }
                mllm_comm.send_backward(grad_dict)
        if mllm_comm.is_current_rank_in_grid(image_encoder_grid):
            # Image encoder receives its gradient
            received_grad = mllm_comm.recv_backward()
            assert received_grad['image_encoder'].shape == (2, 8, 128)
        if mllm_comm.is_current_rank_in_grid(audio_encoder_grid):
            # Audio encoder receives its gradient
            received_grad = mllm_comm.recv_backward()
            assert received_grad['audio_encoder'].shape == (2, 16, 128)

    @pytest.mark.skipif(
        version.parse(torch.__version__) < version.parse('2.3.0'),
        reason="Feature requires PyTorch 2.3 or later",
    )
    def test_send_forward_recv_backward_send_backward_recv_forward(self):
        """Test send_forward_recv_backward and send_backward_recv_forward operations."""
        if not dist.is_initialized():
            pytest.skip("Distributed not initialized")

        # Create process group grids for each module
        image_encoder_grid = create_hypercomm_grid(offset=0, tp=1, cp=1, pp=1, dp=1)
        audio_encoder_grid = create_hypercomm_grid(offset=1, tp=1, cp=1, pp=1, dp=1)
        llm_grid = create_hypercomm_grid(offset=2, tp=2, cp=1, pp=2, dp=1)
        generator_grid = create_hypercomm_grid(offset=6, tp=1, cp=1, pp=1, dp=2)

        # Set up module-grid mapping and topology
        module_to_grid_map = {
            'image_encoder': image_encoder_grid,
            'audio_encoder': audio_encoder_grid,
            'llm': llm_grid,
            'generator': generator_grid,
        }
        topology = {
            'image_encoder': ['llm'],
            'audio_encoder': ['llm'],
            'llm': ['generator'],
            'generator': [],
        }
        config = ModelParallelConfig(pipeline_dtype=torch.float)
        mllm_comm = MultiModulePipelineCommunicator(module_to_grid_map, topology, config)

        # Simulate bidirectional send/recv for forward and backward in pipeline

        # Encoder stages send forward to the first stage of LLM, and receive backward from the first stage of LLM
        if mllm_comm.is_current_rank_in_grid(image_encoder_grid):
            output_dict = {'image_encoder': torch.randn(2, 8, 128).cuda()}
            received_grad = mllm_comm.send_forward_recv_backward(output_dict)
            assert received_grad['image_encoder'].shape == (2, 8, 128)
        if mllm_comm.is_current_rank_in_grid(audio_encoder_grid):
            output_dict = {'audio_encoder': torch.randn(2, 16, 128).cuda()}
            received_grad = mllm_comm.send_forward_recv_backward(output_dict)
            assert received_grad['audio_encoder'].shape == (2, 16, 128)
        if mllm_comm.is_current_rank_in_grid(llm_grid):
            if dist.get_rank() == 2 or dist.get_rank() == 3:
                grad_dict = {
                    'image_encoder': torch.randn(2, 8, 128).cuda(),
                    'audio_encoder': torch.randn(2, 16, 128).cuda(),
                }
                input_dict = mllm_comm.send_backward_recv_forward(grad_dict)
                assert input_dict['image_encoder'].shape == (2, 8, 128)
                assert input_dict['audio_encoder'].shape == (2, 16, 128)

        # First stage of LLM sends forward to the second stage of LLM, and receive backward from the second stage of LLM
        if mllm_comm.is_current_rank_in_grid(llm_grid):
            if dist.get_rank() == 2 or dist.get_rank() == 3:
                output_dict = {'llm': torch.randn(2, 32, 128).cuda()}
                received_grad = mllm_comm.send_forward_recv_backward(
                    output_dict, tensor_shape=(2, 32, 128)
                )
                assert received_grad['llm'].shape == (2, 32, 128)
            if dist.get_rank() == 4 or dist.get_rank() == 5:
                grad_dict = {'llm': torch.randn(2, 32, 128).cuda()}
                input_dict = mllm_comm.send_backward_recv_forward(
                    grad_dict, tensor_shape=(2, 32, 128)
                )
                assert input_dict['llm'].shape == (2, 32, 128)

        # Second stage of LLM sends forward to generator, and receive backward from generator
        if mllm_comm.is_current_rank_in_grid(llm_grid):
            if dist.get_rank() == 4 or dist.get_rank() == 5:
                output_dict = {'llm': torch.randn(2, 32, 128).cuda()}
                received_grad = mllm_comm.send_forward_recv_backward(output_dict)
                assert received_grad['llm'].shape == (2, 32, 128)
        if mllm_comm.is_current_rank_in_grid(generator_grid):
            grad_dict = {'llm': torch.randn(1, 32, 128).cuda()}
            input_dict = mllm_comm.send_backward_recv_forward(grad_dict)
            assert input_dict['llm'].shape == (1, 32, 128)

    @pytest.mark.skipif(
        version.parse(torch.__version__) < version.parse('2.3.0'),
        reason="Feature requires PyTorch 2.3 or later",
    )
    def test_send_forward_recv_forward_with_transformer_blocks(self):
        """Test send_forward and recv_forward operations."""

        # Set model/test dimensions for easier debugging and output comparison
        hidden_size = 16
        sequence_length = 2
        micro_batch_size = 2

        # For reproducibility, set a fixed seed
        torch.manual_seed(12345)
        dtype = torch.float32

        # Create random input hidden states tensor
        hidden_states = torch.randn(
            (sequence_length, micro_batch_size, hidden_size), device="cuda"
        ).to(dtype)
        current_rank = dist.get_rank()

        # ========== Initialize tensor model-parallel environment ==========
        parallel_state_tp = 2
        Utils.initialize_model_parallel(tensor_model_parallel_size=2)

        # ========== Build reference 1D grid and transformer block for weight sharing ==========
        ref_grid = create_hypercomm_grid(offset=0, tp=1, cp=1, pp=1, dp=8)
        ref_pg_collection = _get_pg_collection_from_grid(ref_grid)
        ref_block = _create_transformer_block(
            dtype=dtype, hidden_size=hidden_size, pg_collection=ref_pg_collection
        )
        _avg_params(
            ref_block, ref_grid.get_pg("dp")
        )  # Ensure parameters are averaged across data parallel (DP)

        # ========== Create different transformer blocks for each model stage ==========
        # Image encoder
        image_encoder_block, image_encoder_grid = get_transformer_block_and_grid(
            ref_block,
            tp_size=1,
            cp_size=1,
            pp_size=1,
            dp_size=1,
            grid_offset=0,
            hidden_size=hidden_size,
            dtype=dtype,
        )
        # Audio encoder
        audio_encoder_block, audio_encoder_grid = get_transformer_block_and_grid(
            ref_block,
            tp_size=1,
            cp_size=1,
            pp_size=1,
            dp_size=1,
            grid_offset=1,
            hidden_size=hidden_size,
            dtype=dtype,
        )
        # LLM (Large Language Model) block with tensor & pipeline parallelism
        llm_block, llm_grid = get_transformer_block_and_grid(
            ref_block,
            tp_size=2,
            cp_size=1,
            pp_size=2,
            dp_size=1,
            grid_offset=2,
            hidden_size=hidden_size,
            dtype=dtype,
        )
        # Generator block (final stage) with DP=2
        generator_block, generator_grid = get_transformer_block_and_grid(
            ref_block,
            tp_size=1,
            cp_size=1,
            pp_size=1,
            dp_size=2,
            grid_offset=6,
            hidden_size=hidden_size,
            dtype=dtype,
        )

        # ========== Define module-to-grid correspondence and pipeline topology ==========
        module_to_grid_map = {
            'image_encoder': image_encoder_grid,
            'audio_encoder': audio_encoder_grid,
            'llm': llm_grid,
            'generator': generator_grid,
        }
        topology = {
            'image_encoder': ['llm'],  # image_encoder sends output to llm
            'audio_encoder': ['llm'],  # audio_encoder sends output to llm
            'llm': ['generator'],  # llm sends output to generator
            'generator': [],  # generator is the final module
        }
        config = ModelParallelConfig(pipeline_dtype=torch.float)
        # Define dimension mapping for sequence, batch, hidden
        dim_mapping = {'s': 0, 'h': 2, 'b': 1}
        seq_dim = dim_mapping['s']

        # Communication handler for multi-module pipeline (send/recv abstraction)
        mllm_comm = MultiModulePipelineCommunicator(
            module_to_grid_map, topology, config, dim_mapping=dim_mapping
        )

        # ========== Run actual distributed pipeline blocks (per process, depending on role) ==========
        if mllm_comm.is_current_rank_in_grid(image_encoder_grid):
            # Image encoder rank: run forward and send output
            image_encoder_output = image_encoder_block(
                hidden_states=hidden_states, attention_mask=None
            )
            output_dict = {'image_encoder': image_encoder_output}
            mllm_comm.send_forward(output_dict)
        if mllm_comm.is_current_rank_in_grid(audio_encoder_grid):
            # Audio encoder rank: run forward and send output
            audio_encoder_output = audio_encoder_block(
                hidden_states=hidden_states, attention_mask=None
            )
            output_dict = {'audio_encoder': audio_encoder_output}
            mllm_comm.send_forward(output_dict)
        if mllm_comm.is_current_rank_in_grid(llm_grid):
            if dist.get_rank() == 2 or dist.get_rank() == 3:
                # LLM stage 0 (receives both image and audio, concatenates along seq_dim)
                input_dict = mllm_comm.recv_forward()
                llm_output = llm_block(
                    hidden_states=torch.cat(
                        [input_dict['image_encoder'], input_dict['audio_encoder']], dim=seq_dim
                    ),
                    attention_mask=None,
                )
                output_dict = {'llm': llm_output}
                mllm_comm.send_forward(output_dict)
            else:
                # LLM stage 1 (receives output of previous LLM stage)
                input_dict = mllm_comm.recv_forward(
                    tensor_shape=(sequence_length * 2, micro_batch_size, hidden_size)
                )
                llm_output = llm_block(hidden_states=input_dict['llm'], attention_mask=None)
                output_dict = {'llm': llm_output}
                mllm_comm.send_forward(output_dict)

        if mllm_comm.is_current_rank_in_grid(generator_grid):
            # Generator block: only receives from llm and runs forward
            input_dict = mllm_comm.recv_forward()
            generator_output = generator_block(hidden_states=input_dict['llm'], attention_mask=None)

        # ========== Build a reference (serial/global) pipeline for correctness checking ==========
        global_image_encoder_block, _ = get_transformer_block_and_grid(
            ref_block,
            tp_size=parallel_state_tp,
            use_global_parallel_state=True,
            hidden_size=hidden_size,
            dtype=dtype,
        )
        global_audio_encoder_block, _ = get_transformer_block_and_grid(
            ref_block,
            tp_size=parallel_state_tp,
            use_global_parallel_state=True,
            hidden_size=hidden_size,
            dtype=dtype,
        )
        global_llm_block_pp_rank_0, _ = get_transformer_block_and_grid(
            ref_block,
            tp_size=parallel_state_tp,
            use_global_parallel_state=True,
            hidden_size=hidden_size,
            dtype=dtype,
        )
        global_llm_block_pp_rank_1, _ = get_transformer_block_and_grid(
            ref_block,
            tp_size=parallel_state_tp,
            use_global_parallel_state=True,
            hidden_size=hidden_size,
            dtype=dtype,
        )
        global_generator_block, _ = get_transformer_block_and_grid(
            ref_block,
            tp_size=parallel_state_tp,
            use_global_parallel_state=True,
            hidden_size=hidden_size,
            dtype=dtype,
        )

        # Run each stage sequentially as a global pipeline (for truth)
        global_image_encoder_output = global_image_encoder_block(
            hidden_states=hidden_states, attention_mask=None
        )
        global_audio_encoder_output = global_audio_encoder_block(
            hidden_states=hidden_states, attention_mask=None
        )
        # Compare output between global and distributed blocks for image/audio stage
        if current_rank == 0:
            torch.testing.assert_close(
                global_image_encoder_output, image_encoder_output, rtol=1e-3, atol=1e-3
            )
        if current_rank == 1:
            torch.testing.assert_close(
                global_audio_encoder_output, audio_encoder_output, rtol=1e-3, atol=1e-3
            )

        # Feed outputs to LLM stages (emulate pipeline cut with concatenation)
        global_llm_input = torch.cat(
            [global_image_encoder_output, global_audio_encoder_output], dim=seq_dim
        )
        global_llm_pp_rank_0_output = global_llm_block_pp_rank_0(
            hidden_states=global_llm_input, attention_mask=None
        )
        if current_rank == 2 or current_rank == 3:
            torch.testing.assert_close(
                global_llm_pp_rank_0_output, llm_output, rtol=1e-3, atol=1e-3
            )
        global_llm_pp_rank_1_output = global_llm_block_pp_rank_1(
            hidden_states=global_llm_pp_rank_0_output, attention_mask=None
        )
        if current_rank == 4 or current_rank == 5:
            torch.testing.assert_close(
                global_llm_pp_rank_1_output, llm_output, rtol=1e-3, atol=1e-3
            )

        # Generator output and comparison to distributed output (for each DP chunk)
        global_generator_block_output = global_generator_block(
            hidden_states=global_llm_pp_rank_1_output, attention_mask=None
        )
        global_generator_block_chunks = torch.split(
            global_generator_block_output, global_generator_block_output.shape[1] // 2, dim=1
        )
        if current_rank == 6:
            torch.testing.assert_close(
                global_generator_block_chunks[0], generator_output, rtol=1e-3, atol=1e-3
            )
        if current_rank == 7:
            torch.testing.assert_close(
                global_generator_block_chunks[1], generator_output, rtol=1e-3, atol=1e-3
            )

    @pytest.mark.skipif(
        version.parse(torch.__version__) < version.parse('2.3.0'),
        reason="Feature requires PyTorch 2.3 or later",
    )
    @pytest.mark.parametrize(
        "grid1_tp, grid1_pp, grid1_dp, grid2_tp, grid2_pp, grid2_dp, parallel_state_tp",
        [
            (2, 1, 1, 2, 1, 1, 2),  # TP2PP1DP1 to TP2PP1DP1
            (2, 1, 1, 2, 2, 1, 2),  # TP2PP1DP1 to TP2PP2DP1
            (2, 2, 1, 2, 2, 1, 2),  # TP2PP2DP1 to TP2PP2DP1
            (4, 1, 1, 4, 1, 1, 4),  # TP4DP1 to TP4DP1
            (2, 1, 2, 4, 1, 1, 2),  # TP2DP2 to TP4DP1
            (4, 1, 1, 2, 1, 2, 2),  # TP4DP1 to TP2DP2
            (2, 1, 2, 1, 1, 4, 2),  # TP2DP2 to TP1DP4
        ],
    )
    def test_send_forward_recv_forward_with_transformer_blocks_and_different_parallelisms(
        self, grid1_tp, grid1_pp, grid1_dp, grid2_tp, grid2_pp, grid2_dp, parallel_state_tp
    ):
        """Test bridge communicator with two transformer blocks having different process group configurations."""
        # Model and input configuration
        hidden_size = 16
        sequence_length = 2
        micro_batch_size = 8
        torch.manual_seed(12345)
        dtype = torch.float32

        # Create random input tensor on CUDA
        hidden_states = torch.randn(
            (sequence_length, micro_batch_size, hidden_size), device="cuda"
        ).to(dtype)
        hidden_states_ref = hidden_states.clone()
        current_rank = dist.get_rank()

        # Initialize model parallel with desired TP
        Utils.initialize_model_parallel(tensor_model_parallel_size=parallel_state_tp)

        # Build a reference grid and block for parameter sharing & DP averaging
        ref_grid = create_hypercomm_grid(offset=0, tp=1, cp=1, pp=1, dp=8)
        ref_pg_collection = _get_pg_collection_from_grid(ref_grid)
        ref_block = _create_transformer_block(
            dtype=dtype, hidden_size=hidden_size, pg_collection=ref_pg_collection
        )
        _avg_params(
            ref_block, ref_grid.get_pg("dp")
        )  # Synchronize parameters across DP for reproducibility

        # ====== Create two transformer block+grid pairs with different TP/DP settings ======
        block_grid_1, grid_1 = get_transformer_block_and_grid(
            ref_block,
            tp_size=grid1_tp,
            pp_size=grid1_pp,
            dp_size=grid1_dp,
            grid_offset=0,
            hidden_size=hidden_size,
            dtype=dtype,
        )

        block_grid_2, grid_2 = get_transformer_block_and_grid(
            ref_block,
            tp_size=grid2_tp,
            pp_size=grid2_pp,
            dp_size=grid2_dp,
            grid_offset=grid_1.size,
            hidden_size=hidden_size,
            dtype=dtype,
        )

        dist.barrier()  # Synchronize ranks before communication

        # Module-grid map and pipeline communication topology
        module_to_grid_map = {'image_encoder': grid_1, 'llm': grid_2}
        topology = {
            'image_encoder': ['llm'],  # image_encoder sends forward results to llm
            'llm': [],  # llm is the last stage here
        }
        config = ModelParallelConfig(pipeline_dtype=torch.float)
        mllm_comm = MultiModulePipelineCommunicator(
            module_to_grid_map, topology, config, dim_mapping={'s': 0, 'h': 2, 'b': 1}
        )

        output_grid_2 = None
        # If current rank is in the first grid, run first block and send output
        if grid_1 is not None and mllm_comm.is_current_rank_in_grid(grid_1):
            rank_module_info = mllm_comm.rank_module_map['image_encoder']
            if rank_module_info.pp_rank == 0:
                hidden_states = block_grid_1(hidden_states=hidden_states, attention_mask=None)
                mllm_comm.send_forward({'image_encoder': hidden_states})
            else:
                input_dict = mllm_comm.recv_forward(
                    tensor_shape=(sequence_length, micro_batch_size, hidden_size)
                )
                hidden_states = input_dict['image_encoder']
                hidden_states = block_grid_1(hidden_states=hidden_states, attention_mask=None)
                mllm_comm.send_forward({'image_encoder': hidden_states})

        # If current rank is in second grid, receive and run the second block
        if grid_2 is not None and mllm_comm.is_current_rank_in_grid(grid_2):
            rank_module_info = mllm_comm.rank_module_map['llm']
            if rank_module_info.pp_rank == 0:
                input_dict = mllm_comm.recv_forward()
                hidden_states = input_dict['image_encoder']
                hidden_states = block_grid_2(hidden_states=hidden_states, attention_mask=None)
                if rank_module_info.pp_rank == rank_module_info.pp_size - 1:
                    output_grid_2 = hidden_states
                else:
                    mllm_comm.send_forward({'llm': hidden_states})
            elif rank_module_info.pp_rank < rank_module_info.pp_size - 1:
                input_dict = mllm_comm.recv_forward(
                    tensor_shape=(
                        sequence_length,
                        (grid1_dp * micro_batch_size) // grid2_dp,
                        hidden_size,
                    )
                )
                hidden_states = input_dict['llm']
                hidden_states = block_grid_2(hidden_states=hidden_states, attention_mask=None)
                mllm_comm.send_forward({'llm': hidden_states})
            else:
                input_dict = mllm_comm.recv_forward(
                    tensor_shape=(
                        sequence_length,
                        (grid1_dp * micro_batch_size) // grid2_dp,
                        hidden_size,
                    )
                )
                hidden_states = input_dict['llm']
                output_grid_2 = block_grid_2(hidden_states=hidden_states, attention_mask=None)

                # Compute expected output shape based on change in DP size (chunk/expand batch dimension appropriately)
                factor = max(grid1_dp, grid2_dp) // min(grid1_dp, grid2_dp)
                expected_output_shape = (
                    sequence_length,
                    (
                        micro_batch_size * factor
                        if grid1_dp > grid2_dp
                        else micro_batch_size // factor
                    ),
                    hidden_size,
                )
                assert (
                    output_grid_2.shape == expected_output_shape
                ), f"Output2 shape mismatch: {output_grid_2.shape}"

        # ====== Reference: global (replicated) pipeline forward for correctness checking ======
        global_block_1, _ = get_transformer_block_and_grid(
            ref_block,
            tp_size=parallel_state_tp,
            use_global_parallel_state=True,
            hidden_size=hidden_size,
            dtype=dtype,
        )
        global_block_2, _ = get_transformer_block_and_grid(
            ref_block,
            tp_size=parallel_state_tp,
            use_global_parallel_state=True,
            hidden_size=hidden_size,
            dtype=dtype,
        )

        for i in range(grid1_pp):
            hidden_states_ref = global_block_1(hidden_states=hidden_states_ref, attention_mask=None)

        for i in range(grid2_pp):
            hidden_states_ref = global_block_2(hidden_states=hidden_states_ref, attention_mask=None)

        # Output comparison under different DP compositions between grids
        if (
            grid_2 is not None
            and mllm_comm.is_current_rank_in_grid(grid_2)
            and rank_module_info.pp_rank == rank_module_info.pp_size - 1
        ):
            if grid1_dp == grid2_dp:
                # DP size matches: all outputs directly compared
                torch.testing.assert_close(hidden_states_ref, output_grid_2, rtol=1e-3, atol=1e-3)
            elif grid1_dp < grid2_dp:
                # If grid2 expands DP: each output_grid_2 chunk corresponds to a split of the reference output
                grid2_dp_ranks = grid_2._gen_rank_enum([x for x in grid_2.dim_names if x != "dp"])
                global_block_2_chunks = torch.split(
                    hidden_states_ref, hidden_states_ref.shape[1] // (grid2_dp // grid1_dp), dim=1
                )
                relevant_chunk = None
                for i, dp_ranks in enumerate(grid2_dp_ranks):
                    if current_rank in dp_ranks:
                        relevant_chunk = global_block_2_chunks[i % len(global_block_2_chunks)]
                torch.testing.assert_close(relevant_chunk, output_grid_2, rtol=1e-3, atol=1e-3)
            else:
                # If DP shrinks (grid1_dp > grid2_dp): just compare the relevant first chunk
                output_grid_2_first_chunk = torch.chunk(output_grid_2, grid1_dp // grid2_dp, dim=1)[
                    0
                ]
                torch.testing.assert_close(
                    hidden_states_ref, output_grid_2_first_chunk, rtol=1e-3, atol=1e-3
                )
