# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""CUDA graph wrapper for ADAM optimizer."""

import logging

import torch

from megatron.core.full_cuda_graph import get_graph_pool, get_shared_capture_stream
from megatron.core.parallel_state import TeardownStage, register_model_parallel_teardown
from megatron.core.transformer.cuda_graphs import no_gc_during_capture

logger = logging.getLogger(__name__)


class OptimizerCudaGraphWrapper:
    """Wrapper class to enable FullIterationCUDAgraph."""

    curr_iteration = 0
    cuda_graph = None
    result = None  # result of the optimizer.step() function

    def __init__(self, optimizer_step_func, cuda_graph_warmup_steps=1, use_single_mempool=False):
        self.optimizer_step_func = optimizer_step_func
        self.cuda_graph_warmup_steps = cuda_graph_warmup_steps
        self.use_single_mempool = use_single_mempool

    def __call__(self, *args, **kwargs):
        assert len(args) == 0, 'optimizer.step() does not accept positional args'
        assert len(kwargs) == 0, 'optimizer.step() does not accept keyword args'

        curr_iteration = self.curr_iter()
        if curr_iteration == self.cuda_graph_warmup_steps:
            logger.info(f'Capture CUDA graph for optimizer!!!')
            torch.distributed.barrier()
            assert OptimizerCudaGraphWrapper.cuda_graph is None
            OptimizerCudaGraphWrapper.cuda_graph = torch.cuda.CUDAGraph()
            torch.cuda.synchronize()
            capture_stream = get_shared_capture_stream()
            with (
                no_gc_during_capture(),
                torch.cuda.graph(
                    OptimizerCudaGraphWrapper.cuda_graph,
                    stream=capture_stream,
                    pool=get_graph_pool(self.use_single_mempool),
                ),
            ):
                OptimizerCudaGraphWrapper.result = self.optimizer_step_func()
            torch.cuda.synchronize()
            torch.distributed.barrier()
            logger.info(f'Optimizer CUDA graph capture done!!!')
        if OptimizerCudaGraphWrapper.cuda_graph is None:
            # Run the eager warmup steps on the stream the graphs are captured on, as the
            # full-iteration forward/backward warmup does. The allocator caches freed memory
            # per stream: with forward/backward on the capture stream and the optimizer on the
            # caller's, neither can reuse the other's cache and warmup peaks well above both
            # eager and the captured steady state.
            caller_stream = torch.cuda.current_stream()
            warmup_stream = get_shared_capture_stream()
            warmup_stream.wait_stream(caller_stream)
            with torch.cuda.stream(warmup_stream):
                OptimizerCudaGraphWrapper.result = self.optimizer_step_func()
            caller_stream.wait_stream(warmup_stream)
        else:
            OptimizerCudaGraphWrapper.cuda_graph.replay()
        OptimizerCudaGraphWrapper.curr_iteration += 1
        return OptimizerCudaGraphWrapper.result

    def curr_iter(self):
        """Return current training iteration."""
        return OptimizerCudaGraphWrapper.curr_iteration

    def next_iter(self):
        """Increment current training iteration."""
        OptimizerCudaGraphWrapper.curr_iteration += 1

    def __del__(self):
        logger.info(f"Destructor called for {type(self.optimizer_step_func).__name__} optimizer!!!")
        self.reset_cuda_graph()

    @classmethod
    def reset_cuda_graph(cls) -> None:
        """Release the captured graph and reset the optimizer capture lifetime."""
        cls.cuda_graph = None
        cls.result = None
        cls.curr_iteration = 0


register_model_parallel_teardown(
    TeardownStage.RELEASE_CUDA_GRAPHS, OptimizerCudaGraphWrapper.reset_cuda_graph
)
