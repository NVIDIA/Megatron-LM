# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""CUDA graph wrapper for ADAM optimizer."""

import logging

import torch

from megatron.core.full_cuda_graph import get_graph_pool, get_shared_capture_stream
from megatron.core.optimizer.optimizer import ensure_capturable_lr_tensors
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
        self._prepare_capturable_lr_tensors(optimizer_step_func)

    @staticmethod
    def _prepare_capturable_lr_tensors(optimizer_step_func) -> None:
        """Ensure wrapped PyTorch Adam/AdamW optimizers use 0-D device tensors for ``lr``."""
        owner = getattr(optimizer_step_func, "__self__", None)
        if owner is None:
            return
        pending = [owner]
        while pending:
            obj = pending.pop()
            if isinstance(obj, (torch.optim.Adam, torch.optim.AdamW)):
                ensure_capturable_lr_tensors(obj)
                continue
            chained = getattr(obj, "chained_optimizers", None)
            if chained is not None:
                pending.extend(chained)
                continue
            inner = getattr(obj, "optimizer", None)
            if inner is not None and inner is not obj:
                pending.append(inner)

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
            OptimizerCudaGraphWrapper.result = self.optimizer_step_func()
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
