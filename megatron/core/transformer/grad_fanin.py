# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Gradient fan-in: sum the gradients of a tensor with several consumers in one buffer.

When a tensor feeds several ops, autograd sums their input gradients with one elementwise add
per extra consumer. A :class:`GradFanIn` collects the contributions itself so a consumer whose
input gradient comes out of a GEMM can add it into the running sum in the GEMM epilogue, and a
fused-norm consumer can add the running sum in its norm-backward kernel. Either way the
separate ``[tokens, hidden]`` add disappears.

Protocol between a fan-in and the consumers that join it (also implemented by Transformer
Engine modules that advertise ``supports_grad_fanin``):

* In forward, every consumer that joins calls :meth:`GradFanIn.add_consumer` once. A
  consumer that does not join is an ordinary autograd consumer of the source tensor.
* In backward, every joined consumer calls :meth:`GradFanIn.finish` exactly once with its
  input gradient. Before computing that gradient it may ask for :meth:`accum_target` (a
  buffer it may add into in place, for example as GEMM output with ``accumulate=True``) or
  :meth:`partial_sum` (read only, for example the extra input of ``rmsnorm_bwd_add``); it then
  passes ``accumulated=True`` to :meth:`finish`. A consumer whose gradient is a new buffer
  that nothing else references passes ``owned=True``.
* :meth:`finish` returns ``None`` to all joined consumers but the last one, which receives the
  complete sum to hand back to autograd.
* A backward pass over a retained graph (``retain_graph=True``) reaches the consumers again.
  Each complete set of :meth:`finish` calls is one round; the next call starts a new round
  with an empty running sum. No consumer can join after the first backward round started.
* All contributions of one round must come from one backward pass (autograd graph task). A
  backward that reaches only some consumers (for example ``torch.autograd.grad`` over part of
  the graph) would leave the round open, and a later backward would finish it with stale
  contributions; :meth:`finish` raises instead.

The fan-in writes in place only into buffers it owns: an ``accumulated`` or ``owned``
contribution. Every other contribution is read only, because autograd can give the same
gradient tensor to other branches. A tap (:class:`GradFanInTap`) contribution is thus read
only; the first owned or accumulated contribution makes the running sum writable.
Contributions may arrive in any order; the result is the same sum.
"""

import weakref
from typing import Optional

import torch


def _current_graph_task_id() -> int:
    """Id of the running backward pass (autograd graph task); -1 outside backward."""
    get_id = getattr(torch._C, "_current_graph_task_id", None)
    return get_id() if get_id is not None else -1


class GradFanIn:
    """Sums the input gradients that several consumers of one tensor produce.

    Args:
        source (torch.Tensor): the tensor whose consumers join this fan-in. Only a weak
            reference is kept; consumers use :meth:`matches` to make sure their input is
            this exact tensor.
    """

    def __init__(self, source: torch.Tensor):
        self._source = weakref.ref(source)
        self.num_consumers = 0
        self.num_finished = 0
        self._backward_started = False
        self._acc: Optional[torch.Tensor] = None
        self._acc_writable = False
        self._round_task = -1

    def matches(self, tensor: torch.Tensor) -> bool:
        """True if ``tensor`` is the source tensor and the fan-in still accepts consumers."""
        return not self._backward_started and self._source() is tensor

    def add_consumer(self) -> None:
        """Register a consumer (forward). It must call :meth:`finish` once in backward."""
        assert not self._backward_started, "Cannot join a gradient fan-in after backward started."
        self.num_consumers += 1

    def accum_target(self) -> Optional[torch.Tensor]:
        """Running sum a consumer may add into in place, or ``None`` if it is read only."""
        return self._acc if self._acc_writable else None

    def partial_sum(self) -> Optional[torch.Tensor]:
        """Running sum for read-only use, or ``None`` before the first contribution.

        The fan-in may not own this tensor: do not write into it.
        """
        return self._acc

    def finish(
        self, grad: Optional[torch.Tensor], accumulated: bool, owned: bool = False
    ) -> Optional[torch.Tensor]:
        """Record one consumer's input gradient (backward).

        Args:
            grad (torch.Tensor, optional): the consumer's input gradient, ``None`` if it has
                none.
            accumulated (bool): ``grad`` already contains the running sum (the consumer used
                :meth:`accum_target` or :meth:`partial_sum`). The fan-in then owns ``grad``.
            owned (bool): ``grad`` is a new buffer of the consumer that nothing else
                references, so the fan-in may write into it. Without ``accumulated`` or
                ``owned``, ``grad`` is never written.

        Returns:
            The summed gradient for the last consumer of the round, ``None`` for all others.
        """
        self._backward_started = True
        task = _current_graph_task_id()
        if self.num_finished == 0:
            self._round_task = task
        elif task != self._round_task:
            raise RuntimeError(
                "Gradient fan-in: one round of contributions spans two backward passes (graph "
                f"tasks {self._round_task} and {task}). A backward pass reached only some "
                "consumers of the fan-in, for example torch.autograd.grad over part of the "
                "graph; its sum would be wrong. Run backward over all consumers, or disable "
                "the gradient fan-in option (moe_fuse_input_grad / fused_residual_rmsnorm)."
            )
        if grad is not None:
            writable = accumulated or owned
            if accumulated or self._acc is None:
                self._acc = grad
                self._acc_writable = writable
            elif self._acc_writable:
                self._acc.add_(grad)
            elif writable:
                # The running sum is read only: add it into the owned buffer.
                self._acc = grad.add_(self._acc)
                self._acc_writable = True
            else:
                self._acc = self._acc + grad
                self._acc_writable = True
        self.num_finished += 1
        assert (
            self.num_finished <= self.num_consumers
        ), "More gradient fan-in contributions than registered consumers."
        if self.num_finished == self.num_consumers:
            # The round is complete. A backward pass over a retained graph starts a new one.
            out, self._acc = self._acc, None
            self._acc_writable = False
            self.num_finished = 0
            return out
        return None


class GradFanInTap(torch.autograd.Function):
    """Identity whose backward reports the incoming gradient to a :class:`GradFanIn`."""

    @staticmethod
    def forward(ctx, inp: torch.Tensor, fanin: GradFanIn) -> torch.Tensor:
        """Join ``fanin`` and return a view of ``inp``.

        ``ctx`` keeps ``fanin`` for every backward pass over this graph (``retain_graph``).
        """
        fanin.add_consumer()
        ctx.fanin = fanin
        return inp.view_as(inp)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        """Report ``grad``; return the sum if this is the last contribution.

        Autograd owns ``grad`` and may give the same tensor to other branches, so the fan-in
        only reads it.
        """
        return ctx.fanin.finish(grad, accumulated=False, owned=False), None


def grad_fanin_tap(inp: torch.Tensor, fanin: GradFanIn) -> torch.Tensor:
    """Route the gradient of this use of ``inp`` through ``fanin``."""
    return GradFanInTap.apply(inp, fanin)


class _ModuleFanInAttach:
    """Forward pre-hook that hands a fan-in to a module that supports it.

    The module joins only if its input is the fan-in's source tensor and grad is enabled (so a
    no-grad checkpoint forward, which never runs backward, does not join).
    """

    def __init__(self, fanin: GradFanIn):
        self.fanin = fanin
        self.joined = False

    def __call__(self, module, args):
        if (
            not self.joined
            and args
            and torch.is_grad_enabled()
            and isinstance(args[0], torch.Tensor)
            and self.fanin.matches(args[0])
        ):
            module._grad_fanin = self.fanin
            self.fanin.add_consumer()
            self.joined = True


class attach_grad_fanin:
    """Context manager: let ``module`` join ``fanin`` for the forward calls in the block.

    No-op if ``module`` does not advertise ``supports_grad_fanin`` (Transformer Engine
    ``Linear`` / ``LayerNormLinear`` with gradient fan-in support). The module consumes
    ``module._grad_fanin`` in its forward; if it did not (e.g. it took a path without
    fan-in support), the registration is undone so the fan-in never waits for it.
    """

    def __init__(self, module: Optional[torch.nn.Module], fanin: Optional[GradFanIn]):
        self.module = module
        self.fanin = fanin
        self._hook = None
        self._attach = None

    def __enter__(self):
        if (
            self.fanin is not None
            and self.module is not None
            and getattr(self.module, "supports_grad_fanin", False)
        ):
            self._attach = _ModuleFanInAttach(self.fanin)
            self._hook = self.module.register_forward_pre_hook(self._attach)
        return self

    @property
    def joined(self) -> bool:
        """Whether the module joined the fan-in."""
        return self._attach is not None and self._attach.joined

    def __exit__(self, *exc):
        if self._hook is not None:
            self._hook.remove()
            if self.module.__dict__.pop("_grad_fanin", None) is not None:
                # Not consumed by the module's forward: it will not report in backward.
                self.fanin.num_consumers -= 1
                self._attach.joined = False
        return False
