# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.

"""Training callbacks for Megatron.

This module provides a lightweight callback system for injecting custom logic
into the training loop without modifying framework code.

Two registration patterns are supported:

1. Class-based: Subclass `Callback` and override event methods
   ```python
   class MyCallback(Callback):
       def on_train_start(self, context):
           print("Training started!")

   pretrain(config, forward_step_func, callbacks=[MyCallback()])
   ```

2. Functional: Register functions directly with `CallbackManager`
   ```python
   manager = CallbackManager()
   manager.register("on_train_step_end", my_logging_fn)
   pretrain(config, forward_step_func, callbacks=manager)
   ```

Both patterns can be mixed. Callbacks trigger in registration order.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

    from megatron.core.optimizer import MegatronOptimizer
    from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler
    from megatron.core.transformer import MegatronModule
    from megatron.training.state import TrainState


logger: logging.Logger = logging.getLogger(__name__)


VALID_EVENTS: frozenset[str] = frozenset(
    {
        "on_setup_start",
        "on_data_init_start",
        "on_train_start",
        "on_train_step_start",
        "on_train_step_end",
        "on_log",
        "on_tensorboard_log",
        "on_experiment_log",
        "on_checkpoint_saved",
        "on_train_end",
        "on_eval_start",
        "on_eval_step_start",
        "on_eval_step_end",
        "on_eval_end",
        "on_test_start",
        "on_test_step_start",
        "on_test_step_end",
        "on_test_end",
    }
)


@dataclass
class CallbackContext:
    """Context passed to callbacks.

    Contains framework objects and a persistent user_state dict.
    Modifying framework objects is at the user's own risk.

    Attributes:
        model: List of model chunks.
        user_state: Mutable dict for storing user data across callback invocations.
        optimizer: Optimizer instance. Available during training events only.
        scheduler: Learning rate scheduler. Available during training events only.
        train_state: Mutable and checkpointable training state. Available across training lifecycle.
        loss_dict: Reduced losses from training step. Available in on_train_step_end.
        grad_norm: Gradient norm. Available in on_train_step_end if computed.
        skipped_iter: Whether the iteration was skipped. Available in on_train_step_end.
        total_loss_dict: Aggregated eval losses. Available in on_eval_end.
        timers_to_log: Mutable timer-name list; append to include extra timers. In on_log.
        log_fragments: Mutable list; append strings to extend the stdout log line. In on_log.
        batch_size: Global batch size of that iteration. In on_log, on_tensorboard_log,
            and on_experiment_log.
        elapsed_time_per_iteration: Seconds per iteration over the log interval. In on_log.
        throughput: TFLOP/s per GPU over the log interval, or None when not logged. In on_log.
        durable_iteration: Iteration of the durable checkpoint. In on_checkpoint_saved.
        checkpointing_context: The loop's checkpointing context. From on_setup_start onwards.
    """

    model: list[MegatronModule] | None
    user_state: dict = field(default_factory=dict)

    optimizer: MegatronOptimizer | None = None
    scheduler: OptimizerParamScheduler | None = None
    train_state: TrainState | None = None

    loss_dict: dict[str, torch.Tensor] | None = None
    grad_norm: float | None = None
    skipped_iter: bool | None = None

    total_loss_dict: dict[str, torch.Tensor] | None = None

    timers_to_log: list[str] | None = None
    log_fragments: list[str] | None = None
    batch_size: int | None = None
    elapsed_time_per_iteration: float | None = None
    throughput: float | None = None
    durable_iteration: int | None = None
    checkpointing_context: dict | None = None


class Callback:
    """Base class for organizing callbacks.

    Subclass and override methods for events you want to handle.
    All methods are no-ops by default.

    Example:
        ```python
        class MyCallback(Callback):
            def on_train_start(self, context):
                context.user_state['start_time'] = time.time()

            def on_train_end(self, context):
                elapsed = time.time() - context.user_state['start_time']
                print(f"Training took {elapsed:.2f}s")

        pretrain(config, forward_step_func, callbacks=[MyCallback()])
        ```
    """

    def on_setup_start(self, context: CallbackContext) -> None:
        """Called before the model/optimizer are built (context.model is None)."""
        pass

    def on_data_init_start(self, context: CallbackContext) -> None:
        """Called after model/optimizer/checkpoint are ready, before dataset files are opened.

        This is the correct place to run JIT warmup with mock data and to log
        MLPerf init_stop/run_start markers, ensuring no real dataset I/O occurs
        before run_start is recorded.
        """
        pass

    def on_train_start(self, context: CallbackContext) -> None:
        """Called after model.train(), before training loop begins."""
        pass

    def on_train_step_start(self, context: CallbackContext) -> None:
        """Called at the start of each training step."""
        pass

    def on_train_step_end(self, context: CallbackContext) -> None:
        """Called after each training step completes."""
        pass

    def on_log(self, context: CallbackContext) -> None:
        """Called during periodic logging (respects --log-interval)."""
        pass

    def on_tensorboard_log(self, context: CallbackContext) -> None:
        """Called on the ranks that own a TensorBoard writer, at --tensorboard-log-interval."""
        pass

    def on_experiment_log(self, context: CallbackContext) -> None:
        """Called on ranks owning an experiment writer, at --tensorboard-log-interval.

        Independent of whether TensorBoard is enabled.
        """
        pass

    def on_checkpoint_saved(self, context: CallbackContext) -> None:
        """Called once a checkpoint is durable (after async finalization for async saves)."""
        pass

    def on_train_end(self, context: CallbackContext) -> None:
        """Called after training loop completes."""
        pass

    def on_eval_start(self, context: CallbackContext) -> None:
        """Called before the evaluation loop begins."""
        pass

    def on_eval_step_start(self, context: CallbackContext) -> None:
        """Called at the start of each evaluation step."""
        pass

    def on_eval_step_end(self, context: CallbackContext) -> None:
        """Called after each evaluation step completes."""
        pass

    def on_eval_end(self, context: CallbackContext) -> None:
        """Called after evaluation completes."""
        pass

    def on_test_start(self, context: CallbackContext) -> None:
        """Called before the test loop begins."""
        pass

    def on_test_step_start(self, context: CallbackContext) -> None:
        """Called at the start of each test step."""
        pass

    def on_test_step_end(self, context: CallbackContext) -> None:
        """Called after each test step completes."""
        pass

    def on_test_end(self, context: CallbackContext) -> None:
        """Called after the test loop completes."""
        pass


class CallbackManager:
    """Manages registration and execution of training callbacks.

    Supports two registration patterns:

    1. Class-based: Use add() with Callback subclass instances
       ```python
       manager.add(MyCallback())
       manager.add([CallbackA(), CallbackB()])
       ```

    2. Functional: Use register() with event name and callable
       ```python
       manager.register("on_train_start", my_function)
       ```

    Both patterns can be mixed. Callbacks trigger in registration order.

    The manager also owns a `user_state` dictionary that persists across all
    callback invocations, allowing callbacks to share state.

    Example:
        ```python
        manager = CallbackManager()
        manager.add(MyCallback())
        manager.register("on_eval_end", lambda ctx: print("Eval done!"))
        pretrain(config, forward_step_func, callbacks=manager)
        ```
    """

    def __init__(self) -> None:
        """Initialize the callback manager with empty callback lists and user state."""
        self._callbacks: dict[str, list[Callable[[CallbackContext], None]]] = {event: [] for event in VALID_EVENTS}
        self._active_events: set[str] = set()
        self._callback_context: CallbackContext = CallbackContext(model=None, user_state={})

    @property
    def callback_context(self) -> CallbackContext:
        """Mutable dataclass for tracking context passed to callbacks.

        Updated by the training loop when new context becomes available.

        Field Availability by Event:
            user_state: Available in all events.
            train_state: Available from on_setup_start onward.
            model, optimizer, scheduler: Available from on_data_init_start onward.
            checkpointing_context: Available from on_setup_start onward.
            batch_size, elapsed_time_per_iteration, throughput: Available in on_log.
            durable_iteration: Available in on_checkpoint_saved.
            log_fragments, timers_to_log: Available from first on_log onward.
            loss_dict, grad_norm, skipped_iter: Available from first on_train_step_end onward.
            total_loss_dict: Available from first on_eval_end onward.
        """
        return self._callback_context

    @property
    def user_state(self) -> dict:
        """Mutable dictionary for storing user data across callback invocations."""
        return self._callback_context.user_state

    def add(self, callback: Callback | list[Callback]) -> None:
        """Register one or more Callback instances.

        Scans for methods that override the Callback base class and
        registers them to their corresponding events.

        Args:
            callback: Single Callback instance or list of Callback instances.

        Example:
            ```python
            manager.add(MyCallback())
            manager.add([TimingCallback(), LoggingCallback()])
            ```
        """
        callbacks = callback if isinstance(callback, list) else [callback]

        for cb in callbacks:
            for event_name in VALID_EVENTS:
                method = getattr(cb, event_name, None)
                base_method = getattr(Callback, event_name, None)
                if method is not None and method.__func__ is not base_method:
                    self._callbacks[event_name].append(method)
                    self._active_events.add(event_name)

    def register(self, event_name: str, fn: Callable[[CallbackContext], None]) -> None:
        """Register a callback function for a specific event.

        Args:
            event_name: Event to register for. Valid events:
                - "on_setup_start"
                - "on_data_init_start"
                - "on_train_start"
                - "on_train_step_start"
                - "on_train_step_end"
                - "on_log"
                - "on_train_end"
                - "on_eval_start"
                - "on_eval_step_start"
                - "on_eval_step_end"
                - "on_eval_end"
                - "on_test_start"
                - "on_test_step_start"
                - "on_test_step_end"
                - "on_test_end"
            fn: Callback function with signature (CallbackContext) -> None.

        Raises:
            ValueError: If event_name is not valid.

        Example:
            ```python
            manager.register("on_train_step_end", my_logging_fn)
            ```
        """
        if event_name not in VALID_EVENTS:
            raise ValueError(f"Unknown event '{event_name}'. Valid events: {VALID_EVENTS}")
        self._callbacks[event_name].append(fn)
        self._active_events.add(event_name)

    @property
    def events(self) -> frozenset[str]:
        """Set of valid event names for registration."""
        return VALID_EVENTS

    def list_callbacks(self, event_name: str) -> list[Callable[[CallbackContext], None]]:
        """Return list of callbacks registered for an event.

        Args:
            event_name: Name of the event.

        Returns:
            List of registered callables (in execution order).

        Raises:
            ValueError: If event_name is not valid.
        """
        if event_name not in VALID_EVENTS:
            raise ValueError(f"Unknown event '{event_name}'. Valid events: {VALID_EVENTS}")
        return list(self._callbacks[event_name])

    def has_callbacks(self, event_name: str) -> bool:
        """Check if any callbacks are registered for an event.

        Args:
            event_name: Name of the event.

        Returns:
            True if at least one callback is registered for the event.
        """
        return event_name in self._active_events

    def trigger(self, event_name: str) -> None:
        """Execute all callbacks for an event, if any are registered.

        Exceptions from callbacks propagate to the caller.

        Args:
            event_name: Name of the event to trigger.
        """
        if self.has_callbacks(event_name):
            for fn in self._callbacks[event_name]:
                fn(self.callback_context)


def normalize_callbacks(
    callbacks: list[Callback] | CallbackManager | None,
) -> CallbackManager:
    """Normalize callbacks argument to a CallbackManager.

    This helper is used internally by pretrain() to accept multiple input formats.

    Args:
        callbacks: Either a list of Callback instances, a CallbackManager,
            or None.

    Returns:
        A CallbackManager instance.
    """
    if callbacks is None:
        return CallbackManager()
    if isinstance(callbacks, CallbackManager):
        return callbacks
    # It's a list of Callback instances
    manager = CallbackManager()
    manager.add(callbacks)
    return manager
