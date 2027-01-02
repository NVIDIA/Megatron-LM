# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

import collections
import copy
import datetime
import logging
import math
import os
import random
import re
import types
from collections import defaultdict
from contextlib import contextmanager
from enum import Enum
from typing import Any, Callable, Iterable, Iterator, List, NamedTuple, Optional, Set, Tuple, Union

import numpy as np
import torch
from torch.utils import _pytree

from megatron.core._rank_utils import log_single_rank, safe_get_rank
from megatron.core.dist_checkpointing.mapping import ShardedObject
from megatron.core.typed_torch import copy_signature

"""DISCLAIMER: THIS IS AN EXPERIMENTAL FEATURE.

The rerun state machine implementation in this file is alpha-level code to help
with attribution of unexpected results (e.g. NaN, spiky loss, etc.). This code
has not been tested at scale so should not be assumed to be accurate. Nodes
flagged by this code as potentially faulty should be subjected to standard
diagnostic test suites for a definitive diagnosis.

Also note that experimental features may break existing APIs.
"""

logger = logging.getLogger(__name__)

_GLOBAL_RERUN_STATE_MACHINE: Optional["RerunStateMachine"] = None

# Exit code returned when job needs to be restarted to disambiguate the results.
EXIT_CODE_RESUME_TO_DISAMBIGUATE: int = 16

# Exit code returned when job failed on result validation.
EXIT_CODE_FAILED_ON_RESULT_VALIDATION: int = 17

SerializableStateType = Union[list, dict]
DataIteratorArgType = Optional[Union["RerunDataIterator", list["RerunDataIterator"]]]


class Caller(NamedTuple):
    """Class capturing where validate_result() is called from."""

    message: str
    rank: int


class Call(NamedTuple):
    """Class capturing a function call."""

    caller: Caller
    sequence: int


class RerunDiagnostic(str, Enum):
    """Enum representing the different diagnostic attributions.

    CORRECT_RESULT: the result was the expected result given the input.
    TRANSIENT_ERROR: the result could not be reproduced on the same GPU.
    PERSISTENT_ERROR: the result could be reproduced on the same GPU, but
        not on a different GPU.
    """

    CORRECT_RESULT = "correct_result"
    TRANSIENT_ERROR = "transient_error"
    PERSISTENT_ERROR = "persistent_error"


class RerunMode(str, Enum):
    """Enum representing the different run mode for the rerun state machine."""

    DISABLED = "disabled"
    VALIDATE_RESULTS = "validate_results"
    REPORT_DETERMINISM_STATS = "report_determinism_stats"


class RerunState(Enum):
    """Enum representing the different states of the rerun state machine.

    Description of states (would benefit from a diagram):
    - NOT_RUNNING_YET
        State before the should_rerun_forward_and_backward while loop has been entered (and
        not restarting from a checkpoint for a 2nd re-run), and after it has been successfully
        completed (all validation succeeded).
    - INITIAL_RUN
        State during the initial run of the should_rerun_forward_and_backward while loop.
    - RERUNNING_IN_PLACE
        State during the second run of the should_rerun_forward_and_backward (1+ validation has
        failed).
    - WILL_RERUN_FROM_CHECKPOINT
        State after the should_rerun_forward_and_backward while loop has exited (on initial job run)
        and before the while loop has been entered (on the second job run restarted from the
        checkpoint) when the 1st re-run yielded the same result than on the initial run.
    - RERUNNING_FROM_CHECKPOINT
        State during first (and only) run of the should_rerun_forward_and_backward while loop when
        the job was restarted from a checkpoint.
    - RERUNNING_AGAIN_FROM_CHECKPOINT
        State when the re-run from checkpoint was rescheduled on the same potentially faulty GPU.
    """

    NOT_RUNNING_YET = 0
    INITIAL_RUN = 1
    RERUNNING_IN_PLACE = 2
    WILL_RERUN_FROM_CHECKPOINT = 3
    RERUNNING_FROM_CHECKPOINT = 4
    RERUNNING_AGAIN_FROM_CHECKPOINT = 5


class RerunValidationStatus(str, Enum):
    """Enum representing the status of a record in the tracker log file"""

    RERUN_DISABLED = "rerun_disabled"
    INITIAL_RUN = "initial_run"
    FIRST_RERUN_NOT_REPRODUCIBLE = "first_rerun_not_reproducible"
    FIRST_RERUN_REPRODUCIBLE = "first_rerun_reproducible"
    SECOND_RERUN_NOT_REPRODUCIBLE = "second_rerun_not_reproducible"
    SECOND_RERUN_REPRODUCIBLE = "second_rerun_reproducible"


COMPARISON_MATCH: float = 0.0
COMPARISON_MISMATCH: float = math.inf


class RerunStateMachine:
    """Class implementing the re-run state machine used to validate calculations.

    This class is a singleton and should not be instantiated directly. The instance
    should be initialized by calling the initialize_rerun_state_machine() helper function instead.

    Args:
        state_save_func: optional function to save any additional state that needs
                    to be restore to rerun the iteration.
        state_restore_func: optional function to restore the state saved by state_save_func.
        mode: operating mode for the rerun state machine, default is disabled.
        error_injector: optional result injection engine, default is no result injection.
        result_rejected_tracker_filename: optional name of file tracking `result rejected` events.

    Example usage:

        def state_save_func():
            # save any custom state that may change during the
            # forward-backward pass and that needs to be saved/restored
            # when re-running the iteration (Python/NumPy/Pytorch/CUDA
            # RNG states already taken care of)
            return {
                'mystate': get_state(...)
            }

        def state_restore_func(state_dict):
            restore_state(state_dict['mystate'])

        initialize_rerun_state_machine(
            state_save_func=state_save_func,
            state_restore_func=state_restore_func,
            error_injector=RerunErrorInjector(
                error_injection_rate=100000,
                error_injection_type=RerunDiagnostic.TRANSIENT_ERROR,
            ),
        )

    To use the rerun state machine, the training code needs to be modified as described in the
    documentation for each of the public methods.

    Caveats and assumptions:
    1) A core assumption of the rerun state machine is that execution (flow control) of the
    iteration is deterministic w.r.t. the state captured by the rerun state (_save_state() and
    _restore_state() methods below). More specifically, the requirement is that a re-run of the
    iteration yields the same calls to validate_results() as in the initial run.
    On the other hand, computations are NOT required to be deterministic, i.e. results may vary
    slightly across re-runs of the iteration.

    2) The re-run logic is currently only able to re-run the current step. It may be that an
    unexpected result (e.g. spiky loss) is the result of a calculation that happened at a previous
    iteration. The current implementation will not catch such issues. We're planning to add the
    capability to re-run multiple steps in a future implementation.
    """

    REPORTING_INTERVAL_ITERATIONS: int = 2

    def __init__(
        self,
        state_save_func: Optional[Callable[[], SerializableStateType]] = None,
        state_restore_func: Optional[Callable[[SerializableStateType], None]] = None,
        mode: RerunMode = RerunMode.DISABLED,
        error_injector: Optional["RerunErrorInjector"] = None,
        result_rejected_tracker_filename: Optional[str] = None,
    ) -> None:
        self.mode: RerunMode = mode
        self.state: RerunState = RerunState.NOT_RUNNING_YET
        # Note: current_iteration is 0-indexed internally; all messages to
        # stdout / stderr and the tracker file add 1 to display 1-indexed iterations.
        self.current_iteration: int = -1
        self.first_iteration_complete = False
        # The flags below are per-rank flags that get all-reduced across all ranks
        # request to rerun iteration  because validation failed (1st re-run).
        self.rerun_requested: bool = False
        # Request to checkpoint to re-run iteration on different GPU (2nd re-run).
        self.checkpoint_requested: bool = False
        # Request to restart job again from checkpoint because got the same GPU (3rd+ re-run).
        self.restart_again_requested: bool = False
        # Request to resume normal execution when no HW fault was detected.
        self.continue_requested: bool = False
        self.logged_sdc_enabled: bool = False
        # None means validation runs immediately. During CUDA graph capture, a list
        # (initially empty) records tensor snapshots and validation arguments for
        # host-side validation after replay.
        self._captured_validation_calls: Optional[list[dict]] = None
        self._deferred_validations: dict[str, list[dict]] = {}

        self.error_injector: RerunErrorInjector = error_injector or RerunErrorInjector()
        self.validation_counts: dict[Caller, int] = defaultdict(int)
        self.failed_validation_call: Optional[Call] = None
        self.initial_result: Any = None
        self.suspicious_node: str = None
        self.suspicious_device: int = None

        # Keep track of `result_rejected` events.
        # Make sure the file can be written to and abort if not.
        self.result_rejected_tracker_filename = result_rejected_tracker_filename
        if self.result_rejected_tracker_filename is not None:
            try:
                with open(self.result_rejected_tracker_filename, "a"):
                    pass
            except Exception as e:
                raise RuntimeError(
                    f"RerunStateMachine result validation log cannot be appended to! ({e})"
                )

        self.saved_state: Optional[SerializableStateType] = None
        self.state_save_func: Optional[Callable[[], SerializableStateType]] = state_save_func
        self.state_restore_func: Optional[Callable[[SerializableStateType], None]] = (
            state_restore_func
        )
        self.data_iterator_checkpoints: Optional[list[SerializableStateType]] = None

        self.large_value_counts: dict[str, int] = {}
        self.max_values: dict[str, float] = {}

        self.saved_results: dict[Call, Any] = {}
        self.stats: dict[Caller, QuickStats] = defaultdict(lambda: QuickStats())
        log_single_rank(logger, logging.WARNING, f"RerunStateMachine initialized in mode {mode}")

    def set_mode(self, mode: RerunMode) -> None:
        """Method to set the operating mode"""

        log_single_rank(logger, logging.WARNING, f"Setting RerunStateMachine mode {mode}")
        self.mode = mode

    def get_mode(self) -> RerunMode:
        """Method to get the operating mode"""

        return self.mode

    def _reduce_any(self, value: Union[bool, List[bool]]) -> Union[bool, Tuple[bool, ...]]:
        """
        All-reduce a boolean value (or multiple boolean values) across the world group.

        If any of the ranks have a True value, return True.
        If all the ranks have a False value, return False.

        For multiple inputs, returns a tuple.
        """
        if isinstance(value, list):
            val_tensor: torch.Tensor = torch.tensor(value, dtype=torch.int32, device='cuda')
            torch.distributed.all_reduce(val_tensor)
            return tuple([x > 0 for x in val_tensor.tolist()])
        else:
            val_tensor: torch.Tensor = torch.tensor([value], dtype=torch.int32, device='cuda')
            torch.distributed.all_reduce(val_tensor)
            return val_tensor.item() > 0

    def should_run_forward_backward(self, data_iterator: DataIteratorArgType) -> bool:
        """Method instructing whether to (re)run the forward-backward pass.

        Args:
            data_iterator: data iterator or list of data iterators used in this step,
                or None if no data iterator
        Returns:
            A boolean telling whether the forward-backward pass should be (re)run.

        Example usage:

            def train_step(data_iterator, ...):
                rerun_state_machine = get_rerun_state_machine()
                while rerun_state_machine.should_rerun_forward_and_backward(data_iterator):
                    optimizer.zero_grad()
                    data = next(data)
                    outputs = model(data)
                    loss = loss_fn(outputs)
                    loss.backward()
                ...
                optimizer.step()
        """

        self.validation_counts = defaultdict(int)

        data_iterators: list[RerunDataIterator] = self._sanitize_data_iterators(data_iterator)

        # Are we about to start the initial run?
        if self.state == RerunState.NOT_RUNNING_YET:
            if self.mode == RerunMode.DISABLED:
                self.state = RerunState.INITIAL_RUN
                self.current_iteration += 1  # Increment self.current_iteration for reporting.
                return True
            if self.data_iterator_checkpoints is not None:
                assert len(self.data_iterator_checkpoints) == len(
                    data_iterators
                ), "data iterator has different length than checkpointed data iterator"
                for i, d in enumerate(data_iterators):
                    d.load_state_dict(self.data_iterator_checkpoints[i])
                self.data_iterator_checkpoints = None
            self._save_state()
            if data_iterators:
                for d in data_iterators:
                    d.advance()
            self.rerun_requested = False
            self.checkpoint_requested = False
            self.restart_again_requested = False
            self.continue_requested = False
            self.injected_result = None
            self.current_iteration += 1
            self.state = RerunState.INITIAL_RUN
            return True
        # Are we done with the initial run?
        elif self.state == RerunState.INITIAL_RUN:
            if self.mode == RerunMode.DISABLED:
                self.state = RerunState.NOT_RUNNING_YET
                return False
            will_rerun = self._reduce_any(self.rerun_requested)
            if not will_rerun:
                self.state = RerunState.NOT_RUNNING_YET
                return False
            if self.mode == RerunMode.VALIDATE_RESULTS and safe_get_rank() == 0:
                logger.warning("Need to rerun step to check reproducibility of initial result")
            self.state = RerunState.RERUNNING_IN_PLACE
            self._restore_state()
            if data_iterators:
                for d in data_iterators:
                    d.rewind()
            return True
        # Are we done with the 1st re-run?
        elif self.state == RerunState.RERUNNING_IN_PLACE:
            # If we are reporting stats rather than validating results, we just continue with
            # normal execution after re-running the step once to compare results.
            if self.mode == RerunMode.REPORT_DETERMINISM_STATS:
                self.state = RerunState.NOT_RUNNING_YET
                self._maybe_report_stats()
                self.saved_results = defaultdict(list)
                return False
            # N.B. We may be able to rely on the behavior of the state machine
            # to produce an equivalent value of self.continue_requested across
            # ranks, since it depends on "fatal". That logic coupling seems
            # brittle though.
            will_continue, will_checkpoint = self._reduce_any(
                [self.continue_requested, self.checkpoint_requested]
            )
            if will_continue:
                log_single_rank(
                    logger,
                    logging.WARNING,
                    "Continuing normal execution because failed validation was not fatal",
                )
                self.state = RerunState.NOT_RUNNING_YET
                return False
            if will_checkpoint:
                self.state = RerunState.WILL_RERUN_FROM_CHECKPOINT
            self._restore_state()
            if data_iterators:
                for d in data_iterators:
                    d.rewind()
            return False
        # Are we about to re-run from a checkpoint?
        elif self.state == RerunState.WILL_RERUN_FROM_CHECKPOINT:
            self.state = RerunState.RERUNNING_FROM_CHECKPOINT
            return True
        # Are we done re-running from a checkpoint?
        elif self.state == RerunState.RERUNNING_FROM_CHECKPOINT:
            will_restart_again, will_continue = self._reduce_any(
                [self.restart_again_requested, self.continue_requested]
            )
            if will_restart_again:
                log_single_rank(
                    logger,
                    logging.WARNING,
                    "Need to restart job from the same checkpoint "
                    "because it was scheduled on the same node/GPU",
                )
                self.state = RerunState.RERUNNING_AGAIN_FROM_CHECKPOINT
            else:
                if will_continue:
                    log_single_rank(
                        logger,
                        logging.WARNING,
                        "Continuing normal execution because failed validation was not fatal",
                    )
                    self.state = RerunState.NOT_RUNNING_YET
            return False
        raise RuntimeError("Should not be here")

    def should_checkpoint_and_exit(self) -> Tuple[bool, bool, int]:
        """Method instructing whether to checkpoint and/or abort the job.

        Args:
            None
        Returns:
            A tuple formed of:
            - a boolean telling whether a checkpoint should be taken.
            - a boolean telling whether the job should be aborted.
            - an exit code (int) to return if aborting (0 if not aborting).

        Example usage:

            def train_step(data_iterator, ...):
                rerun_state_machine = get_rerun_state_machine()
                while rerun_state_machine.should_rerun_forward_and_backward(data_iterator):
                    ...
                should_checkpoint, should_exit, exit_code = (
                    rerun_state_machine.should_checkpoint_and_exit()
                )
                if should_checkpoint:
                    save_checkpoint()
                if should_exit:
                    sys.exit(exit_code)
                optimizer.step()
        """

        self.first_iteration_complete = True
        if self.mode in [RerunMode.DISABLED, RerunMode.REPORT_DETERMINISM_STATS]:
            return False, False, 0
        if self.state == RerunState.RERUNNING_IN_PLACE:
            log_single_rank(
                logger,
                logging.WARNING,
                "Exiting now. The job can be resumed from a previous checkpoint",
            )
            return False, True, EXIT_CODE_FAILED_ON_RESULT_VALIDATION
        elif self.state == RerunState.WILL_RERUN_FROM_CHECKPOINT:
            log_single_rank(
                logger,
                logging.WARNING,
                "Saving a checkpoint and exiting now. Please resume the job "
                "from the checkpoint to rerun the last iteration "
                "and establish a diagnostic",
            )
            return True, True, EXIT_CODE_RESUME_TO_DISAMBIGUATE
        elif self.state == RerunState.RERUNNING_FROM_CHECKPOINT:
            log_single_rank(
                logger,
                logging.WARNING,
                "Exiting now. A checkpoint at the last iteration already exists "
                "if further examination is needed",
            )
            return False, True, EXIT_CODE_FAILED_ON_RESULT_VALIDATION
        elif self.state == RerunState.RERUNNING_AGAIN_FROM_CHECKPOINT:
            log_single_rank(
                logger,
                logging.WARNING,
                "Exiting now. Please resume the job from the same checkpoint "
                "to rerun the last iteration and establish a diagnostic",
            )
            return False, True, EXIT_CODE_RESUME_TO_DISAMBIGUATE
        return False, False, 0

    @contextmanager
    def capture_deferred_validations(self, key: str) -> Iterator[None]:
        """Record validations for a graph, replacing any previous capture under ``key``.

        Capture the value at its original validation site, before later in-place
        operations can change it. Call ``run_deferred_validations(key)`` after each
        replay, before deciding whether to rerun or update the optimizer.
        """
        if self._captured_validation_calls is not None:
            raise RuntimeError("Result-validation capture cannot be nested")
        self._deferred_validations[key] = []
        self._captured_validation_calls = self._deferred_validations[key]
        try:
            yield
        except BaseException:
            self.clear_deferred_validations(key)
            raise
        finally:
            self._captured_validation_calls = None

    def run_deferred_validations(self, key: str) -> None:
        """Validate replayed snapshots without allowing later replays to overwrite saved results."""
        for validation in self._deferred_validations.get(key, []):
            self.validate_result(**{**validation, "result": validation["result"].clone()})

    def clear_deferred_validations(self, key: str) -> None:
        """Release the snapshots and callbacks owned by a graph that is being reset."""
        self._deferred_validations.pop(key, None)

    def validate_result(
        self,
        result: Any,
        rejection_func: Callable[[Any], bool],
        message: str,
        comparison_func: Optional[Callable[[Any, Any], float]] = None,
        tolerance: float = 0.0,
        fatal: bool = True,
    ) -> None:
        """This method verifies a result and possibly triggers a re-run.

        Args:
            result: result to verify.
            rejection_func: function taking a result as input and returning whether the result fails
                validation (e.g. torch.isnan, returns True if result is NaN).
            message: message describing the validation test (e.g. "spiky loss").
            comparison_func: optional function used to compare the results of the original run and
                of a rerun. It should return a float representing the relative difference between
                the 2. The default implementation is for 0-dim float tensors.
            tolerance: tolerance used in combination with comparison_func to determine
                reproducibility of results. Default is no tolerance (deterministic calculations).
            fatal: whether to abort the job when fault attribution is complete
                (transient/permanent/not HW)
        Returns:
            None

        Example usage:

            def train_step(data_iterator, ...):
                rerun_state_machine = get_rerun_state_machine()
                while rerun_state_machine.should_rerun_forward_and_backward(data_iterator):
                    optimizer.zero_grad()
                    data = next(data)
                    outputs = model(data)
                    loss = loss_fn(outputs)
                    rerun_state_machine.validate_result(
                        result=loss,
                        rejection_func=torch.is_nan,    # rejects result if NaN
                        message="loss is NaN",
                        tolerance=0.001,    # max 0.1% difference in results due to non-determinism
                        fatal=True,         # abort job if validation fails
                    )
                    loss.backward()

        We establish the diagnostic using this overall flow:
        - an irreproducible result is detected by rerunning the iteration locally (same GPU) and
          verifying the result is different.
        - a mismatching result is detected by rerunning the iteration on a different GPU by
          verifying the result is different.
        - an expected result is detected by rerunning the iteration on a different GPU and
          verifying the result is the same.
        """

        if self._captured_validation_calls is not None:
            if not isinstance(result, torch.Tensor) or not result.is_cuda:
                raise TypeError("Full-graph result validation requires a CUDA tensor result")
            self._captured_validation_calls.append(
                dict(
                    result=result.detach().clone(),
                    rejection_func=rejection_func,
                    message=message,
                    comparison_func=comparison_func,
                    tolerance=tolerance,
                    fatal=fatal,
                )
            )
            return

        # If reruns are disabled, still validate the result and throw a RuntimeError if it is
        # rejected when fatal. This is a backward-compatible behavior for infs and NaNs.
        if self.mode == RerunMode.DISABLED:
            result_rejected: bool = rejection_func(result)
            if result_rejected:
                self._log_validation_error_to_file(
                    status=RerunValidationStatus.RERUN_DISABLED, result=result, message=message
                )
                rank: int = safe_get_rank()
                node: str = os.uname()[1]
                device: int = torch.cuda.current_device()
                full_message: str = (
                    f"Rank {rank}, node {node}, device {device}, "
                    f"iteration {self.current_iteration + 1}: "
                    f"Unexpected result {_format_log_value(result)} (message='{message}')"
                )
                if fatal:
                    raise RuntimeError(full_message)
                else:
                    logger.warning(full_message)
            return

        if comparison_func is None:
            comparison_func = _compare_floats

        assert (
            self.state != RerunState.NOT_RUNNING_YET
        ), "validate_result should not be called outside of the forward-backward pass"

        validation_call: Call = self._get_validation_call_info(message)

        # Handle the stats reporting mode. In that mode, we rerun every iteration once to collect
        # stats about any non-determinism in the calculations (as a relative difference between the
        # calculations in the initial run and in the re-run). The only assumption here is that the
        # control flow is deterministic (so that the results corresponding to the nth invocation of
        # validate_result() can be compared).

        if self.mode == RerunMode.REPORT_DETERMINISM_STATS:
            if self.state == RerunState.INITIAL_RUN:
                self.rerun_requested = True
                self.saved_results[validation_call] = _snapshot_result(result)
            elif self.state == RerunState.RERUNNING_IN_PLACE:
                initial_result = self.saved_results.get(validation_call, _MISSING_SAVED_RESULT)
                assert (
                    initial_result is not _MISSING_SAVED_RESULT
                ), "Result from initial run missing"
                diff = comparison_func(initial_result, result)
                caller: Caller = Caller(message=message, rank=0)
                self.stats[caller].record(diff)
            return

        def log_failure(message: str, fatal: bool = True) -> None:
            rank: int = safe_get_rank()
            node: str = os.uname()[1]
            device: int = torch.cuda.current_device()
            if fatal:
                logger.error(
                    f"Rank {rank}, node {node}, device {device}, "
                    f"iteration #{self.current_iteration + 1}: {message}!"
                )
            else:
                logger.warning(
                    f"Rank {rank}, node {node}, device {device}, "
                    f"iteration #{self.current_iteration + 1}: {message}!"
                )

        # Emit message in log so that we can identify which jobs have this instrumentation
        # enabled. We do this from the validate_result() method because some jobs may run with
        # the check_for_nan_in_loss_and_grad option but never call validate_result.
        if not self.logged_sdc_enabled:
            self.logged_sdc_enabled = True
            log_single_rank(logger, logging.WARNING, "Result validation enabled")

        # If this the initial run of the iteration, and no unexpected result has already been
        # identified?
        if self.state == RerunState.INITIAL_RUN and not self.rerun_requested:

            # Do not validate results on the first iteration, as we cannot guarantee a checkpoint
            # can be taken before the optimizer has been stepped at least once.
            if not self.first_iteration_complete:
                return

            result_rejected = self.error_injector.maybe_inject() or rejection_func(result)
            if result_rejected:
                self.failed_validation_call = validation_call
                self.initial_result = _snapshot_result(result)
                self.rerun_requested = True
                self._log_validation_error_to_file(
                    status=RerunValidationStatus.INITIAL_RUN, result=result, message=message
                )
                logger.error(
                    f"Unexpected result {_format_log_value(result)} "
                    f"on rank {safe_get_rank()} "
                    f"at iteration #{self.current_iteration + 1} "
                    f"invocation #{validation_call.sequence} "
                    f"(message='{message}')"
                )
        # If this the first rerun (same GPU) or second 2nd rerun (different GPU), and have we
        # reached the validation call that failed during the initial run?
        elif (
            self.state in [RerunState.RERUNNING_IN_PLACE, RerunState.RERUNNING_FROM_CHECKPOINT]
            and validation_call == self.failed_validation_call
        ):
            comparison: float = self.error_injector.maybe_miscompare(
                comparison_func, self.initial_result, result, self.state
            )
            # This is the first re-run.
            if self.state == RerunState.RERUNNING_IN_PLACE:
                if comparison > tolerance:
                    if not fatal:
                        self.continue_requested = True
                    log_failure(
                        "First rerun: unexpected result is not reproducible within the tolerance "
                        f"({_format_log_value(result)} != "
                        f"{_format_log_value(self.initial_result)})",
                        fatal=fatal,
                    )
                    self._log_validation_error_to_file(
                        status=RerunValidationStatus.FIRST_RERUN_NOT_REPRODUCIBLE,
                        result=result,
                        message=message,
                    )
                    log_failure("Possible transient error!", fatal=fatal)

                else:
                    if fatal:
                        self.checkpoint_requested = True
                    else:
                        self.continue_requested = True
                    # Remember the node and device we're running on so that we can check we're not
                    # rerunning on the same GPU when we resume from the checkpoint.
                    self.suspicious_node = os.uname()[1]
                    self.suspicious_device = torch.cuda.current_device()
                    self._log_validation_error_to_file(
                        status=RerunValidationStatus.FIRST_RERUN_REPRODUCIBLE,
                        result=result,
                        message=message,
                    )
                    log_failure(
                        "First rerun: unexpected result is reproducible within the tolerance "
                        f"({_format_log_value(result)} = "
                        f"{_format_log_value(self.initial_result)}). "
                        "Need to rerun on a different GPU to verify correctness.",
                        fatal=fatal,
                    )
            # This is the second re-run.
            elif self.state == RerunState.RERUNNING_FROM_CHECKPOINT:
                # Ensure we're not on the same GPU as the first rerun.
                node = os.uname()[1]
                device = torch.cuda.current_device()
                if node == self.suspicious_node and device == self.suspicious_device:
                    logger.error(
                        f"Got rescheduled on the same GPU. Need to resume again from the same "
                        f"checkpoint (node: {self.suspicious_node}, gpu: {self.suspicious_device})"
                    )
                    self.restart_again_requested = True
                elif comparison > tolerance:
                    self._log_validation_error_to_file(
                        status=RerunValidationStatus.SECOND_RERUN_NOT_REPRODUCIBLE,
                        result=result,
                        message=message,
                    )
                    logger.warning(
                        "Second rerun: unexpected result is not reproducible on a different GPU, "
                        f"therefore was likely incorrect ({_format_log_value(result)} != "
                        f"{_format_log_value(self.initial_result)})"
                    )
                    log_failure("Possible persistent error!", fatal=fatal)
                    if not fatal:
                        self.continue_requested = True
                else:
                    self._log_validation_error_to_file(
                        status=RerunValidationStatus.SECOND_RERUN_REPRODUCIBLE,
                        result=result,
                        message=message,
                    )
                    logger.warning(
                        "Second rerun: unexpected result is reproducible on a different GPU, "
                        f"therefore it was likely correct ({_format_log_value(result)} = "
                        f"{_format_log_value(self.initial_result)})"
                    )
                    log_failure(
                        f"Correct result (but possible Application error) ({message})", fatal=fatal
                    )
                    if not fatal:
                        self.continue_requested = True
            else:
                raise RuntimeError("Should not be here")

    def is_unexpectedly_large(
        self,
        result: torch.Tensor,
        threshold: float,
        context: str,
        num_samples: int = 100,
        resample: bool = False,
    ) -> bool:
        """Helper method to estimate whether a result is unexpectedly large.

        Some calculation errors manifest themselves as results with unexpectedly large
        exponents, e.g. spiky loss or grads. This method keeps track of a value over time
        and flags it if it exceeds a certain threshold expressed as a multiple factor of
        the max value observed.

        Args:
            loss_tensor: a zero-dim tensor containing the current loss.
            threshold: a float representing the minimum trigger threshold
                e.g. 10 means > 10x max absolute value observed.
            context: a string identifying the value. This is used to differentiate
                between different invocations of validate_results targeting different
                values, e.g. loss and grads.
            num_samples: the sample size used to estimate the max value.
                Default is 100 value samples.
            reset: whether to resample the max value. Default is False.
        Returns:
            A boolean telling whether the current loss deviates from the previous
            loss by a factor greater than the threshold

        This method can be passed as a rejection function to the validate_result()
        method.

        Example usage:

            def train_step(data_iterator, ...):
                rerun_machine = get_rerun_machine()
                while rerun_machine.should_rerun_forward_and_backward(data_iterator):
                    optimizer.zero_grad()
                    data = next(data)
                    outputs = model(data)
                    loss = loss_fn(outputs)
                    rerun_machine.validate_result(
                        result=loss,
                        rejection_func=partial(
                            rerun_machine.is_unexpectedly_large,
                            threshold=10,
                            context="loss",
                        ),
                        message="Spiky loss",
                        tolerance=0.0,
                        fatal=False,
                    )
        """

        value: float = math.fabs(result.item())
        # Ignore NaNs and Infs. They should be checked separately.
        if math.isnan(value) or math.isinf(value):
            return False

        if resample or context not in self.large_value_counts:
            self.large_value_counts[context] = 0
        if self.large_value_counts[context] < num_samples:
            self.large_value_counts[context] += 1
            self.max_values[context] = max(self.max_values.get(context, 0.0), value)
            if self.large_value_counts[context] == num_samples:
                logger.warning(f"Max value for {context}: {self.max_values[context]}")
            return False

        return value >= self.max_values[context] * threshold

    def state_dict(
        self, data_iterator: DataIteratorArgType, ckpt_format: str, force: bool = False
    ) -> dict[str, Any]:
        """Method that returns a state dict to be checkpointed.

        Args:
            data_iterator: the data iterator that needs to be checkpointed (or None
                if this checkpoint is not requested by the rerun state machine).
            ckpt_format: the checkpoint format to use.
            force: if True, emit the full state dict even when the machine is
                disabled or no rerun is pending (used on the load path to
                build a matching template).
        Returns:
            A state dict representing the rerun state machine, or None if
            rerun checkpointing is not applicable (mode is DISABLED, or the
            checkpoint format does not support ShardedObject).

        Example usage:

            def save_my_model_checkpoint(data_iterator, ...):
                checkpoint = {}
                ...
                rerun_state_machine = get_rerun_state_machine()
                checkpoint['rerun_state_machine'] = (
                    rerun_state_machine.state_dict(data_iterator, "torch_dist")
                )
                ...
                return checkpoint
        """

        # Short-circuits only apply on the save path. On the load path
        # (``force=True``) we build a template that mirrors whatever the
        # checkpoint happens to contain, regardless of the current mode or
        # ckpt_format -- this preserves the behavior the load path in
        # ``checkpointing.py`` has always relied on.
        if not force:
            # Disabled mode never triggers a rerun workflow, so there's
            # nothing to persist across a restart; keep returning None to
            # avoid bloating the checkpoint.
            if self.mode == RerunMode.DISABLED:
                return None
            # ShardedObject is only supported by the torch_dist format.
            if ckpt_format != "torch_dist":
                log_single_rank(
                    logger,
                    logging.WARNING,
                    "RerunStateMachine checkpoints ONLY SUPPORTED "
                    "for checkpoint format torch_dist",
                )
                return None

        # Data-iterator buffers only need to be checkpointed when a rerun is
        # actually pending. In steady state we skip sanitization so the
        # caller isn't required to have wrapped its iterator in
        # ``RerunDataIterator`` -- that requirement only applies when a
        # fault is mid-flight.
        if self.state == RerunState.NOT_RUNNING_YET and not force:
            data_iterator_checkpoints = None
        else:
            data_iterators: list[RerunDataIterator] = self._sanitize_data_iterators(data_iterator)
            data_iterator_checkpoints = (
                [d.state_dict() for d in data_iterators] if data_iterators else None
            )

        # When saving a step to re-run, the RerunStateMachine state is different across all ranks.
        # We keep the common state in the non-sharded (common) checkpoint and move the rank-level
        # state to a sharded object.
        # In NOT_RUNNING_YET this is all zero/None defaults (a sentinel);
        # in WILL_RERUN_FROM_CHECKPOINT it carries the real fault context. The
        # ShardedObject key/shape/offset are identical in both cases. This keeps the
        # checkpoint's sharded structure constant across saves (a
        # requirement of ``--ckpt-assume-constant-structure``)
        # For details, see GitHub issue NVIDIA/Megatron-LM#4378.
        sharded_dict = {
            "rerun_requested": self.rerun_requested,
            "checkpoint_requested": self.checkpoint_requested,
            "restart_again_requested": self.restart_again_requested,
            "continue_requested": self.continue_requested,
            # logged_sdc_enabled should not be saved (set at the job startup time).
            "error_injector_checkpoint": self.error_injector.state_dict(),
            # validation_counts should not be saved (reset at start of training loop).
            "failed_validation_call": self.failed_validation_call,
            "initial_result": self.initial_result,
            "suspicious_node": self.suspicious_node,
            "suspicious_device": self.suspicious_device,
            # No need to save saved_state (RNG state  already captured in checkpoint).
            "data_iterator_checkpoints": data_iterator_checkpoints,
            "large_value_counts": self.large_value_counts,
            "max_values": self.max_values,
            # No need to save saved_results and stats (resets when job resumes).
        }
        sharded_dict = ShardedObject(
            "rerun_state_machine_state",
            sharded_dict,
            (torch.distributed.get_world_size(),),
            (torch.distributed.get_rank(),),
        )

        state_dict: dict[str, Any] = {
            "mode": self.mode,
            "state": self.state,
            "current_iteration": self.current_iteration,
            "sharded": sharded_dict,
        }
        return state_dict

    def validate_state_dict(self, state_dict: dict[str, Any]) -> bool:
        """Method that validate a checkpoint state dict before loading it.

        Args:
            state_dict: the state dict saved in the checkpoint and originally
                obtained from state_dict().
        Returns:
            bool
        """

        if state_dict is None:
            return False
        if 'state' not in state_dict or state_dict['state'] == RerunState.NOT_RUNNING_YET:
            return False
        return True

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Method that restores the state from a checkpoint.

        Args:
            state_dict: the state dict saved in the checkpoint and originally
                obtained from state_dict().
        Returns:
            None

        Example usage:

            def load_checkpoint(checkpoint, ...)
                ...
                if 'rerun_state_machine' in checkpoint:
                    rerun_state_machine = get_rerun_state_machine()
                    rerun_state_machine.load_state_dict(checkpoint['rerun_state_machine'])
        """

        if self.mode == RerunMode.DISABLED:
            log_single_rank(
                logger,
                logging.WARNING,
                "RerunStateMachine disabled via CLI, ignoring machine state saved in checkpoint",
            )
            return
        log_single_rank(
            logger,
            logging.WARNING,
            "Getting RerunStateMachine state from checkpoint. Will rerun step.",
        )
        self.mode = state_dict["mode"]
        self.current_iteration = state_dict["current_iteration"]
        self.state = state_dict["state"]

        sharded_dict = state_dict["sharded"]
        self.rerun_requested = sharded_dict["rerun_requested"]
        self.checkpoint_requested = sharded_dict["checkpoint_requested"]
        self.restart_again_requested = sharded_dict["restart_again_requested"]
        self.continue_requested = sharded_dict["continue_requested"]
        self.error_injector.load_state_dict(sharded_dict["error_injector_checkpoint"])
        self.failed_validation_call = sharded_dict["failed_validation_call"]
        self.initial_result = sharded_dict["initial_result"]
        self.suspicious_node = sharded_dict["suspicious_node"]
        self.suspicious_device = sharded_dict["suspicious_device"]
        self.data_iterator_checkpoints = sharded_dict["data_iterator_checkpoints"]
        self.large_value_counts = sharded_dict["large_value_counts"]
        self.max_values = sharded_dict["max_values"]

    def _sanitize_data_iterators(
        self, data_iterator: DataIteratorArgType
    ) -> list["RerunDataIterator"]:
        data_iterators: list[RerunDataIterator]
        if self.mode == RerunMode.DISABLED:
            data_iterators = []
        elif not isinstance(data_iterator, list):
            data_iterators = [data_iterator]
        else:
            data_iterators = data_iterator
        data_iterators = [d for d in data_iterators if d is not None]
        for d in data_iterators:
            assert isinstance(
                d, RerunDataIterator
            ), "data iterator is not wrapped with RerunDataIterator"
        return data_iterators

    def _get_validation_call_info(self, message: str) -> Call:
        """Internal method to get the context about the caller to validate_result()."""

        rank: int = safe_get_rank()
        caller = Caller(message=message, rank=rank)
        self.validation_counts[caller] += 1
        sequence: int = self.validation_counts[caller]
        return Call(caller=caller, sequence=sequence)

    def _save_state(self) -> None:
        """Internal method that saves the state that needs to be restored when rewound.

        Any state that may change during the execution of a step before the optimizer is updated,
        e.g. RNG state, should be saved here. The state of the data iterator is taken care
        separately by the RerunDataIterator class.

        At this point, this only consists in the RNG state.
        """

        self.saved_state = {
            "rng_state": {
                "random_rng_state": random.getstate(),
                "np_rng_state": np.random.get_state(),
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state(),
            },
            "other_state": self.state_save_func() if self.state_save_func else None,
            # any other state to save to guarantee deterministic execution?
        }

    def _restore_state(self) -> None:
        """Internal method that restores the state that was saved in _save_state()."""

        rng_state = self.saved_state["rng_state"]
        random.setstate(rng_state["random_rng_state"])
        np.random.set_state(rng_state["np_rng_state"])
        torch.set_rng_state(rng_state["torch_rng_state"])
        torch.cuda.set_rng_state(rng_state["cuda_rng_state"])
        if self.saved_state["other_state"] and self.state_restore_func:
            self.state_restore_func(self.saved_state["other_state"])

    def _maybe_report_stats(self) -> None:
        """Internal method that reports stats if needed."""

        if self.current_iteration % RerunStateMachine.REPORTING_INTERVAL_ITERATIONS == 0:
            if torch.distributed.is_initialized():
                world_size: int = torch.distributed.get_world_size()
                stats_list = [None for _ in range(world_size)]
                rank = torch.distributed.get_rank()
                torch.distributed.gather_object(dict(self.stats), stats_list if rank == 0 else None)
                if rank == 0:
                    callers: Set[Caller] = {c for s in stats_list for c in s.keys()}
                    logger.info("Stats on computation determinism in validation calls")
                    for caller in callers:
                        self.stats[caller].combine(
                            [s.get(caller) for s in stats_list[1:] if s.get(caller)]
                        )
                        logger.info(f"  From validation call '{caller.message}':")
                        logger.info(f"    {self.stats[caller].print_stats()}")
                else:
                    for caller, stats in self.stats.items():
                        stats.reset()
            else:
                logger.info("Stats on computation determinism in validation calls")
                for caller, stats in self.stats.items():
                    logger.info(f"  From validation call '{caller.message}':")
                    logger.info(f"    {stats.print_stats()}")

    def _log_validation_error_to_file(
        self, status: RerunValidationStatus, result: Any, message: str
    ) -> None:
        if self.result_rejected_tracker_filename is not None:
            # Append to log.
            try:
                rank: int = safe_get_rank()
                node: str = os.uname()[1]
                device: int = torch.cuda.current_device()
                with open(self.result_rejected_tracker_filename, "a") as f:
                    f.write(
                        f"ts={datetime.datetime.now()} node={node} device={device} "
                        f"jobID={os.getenv('SLURM_JOBID', 'N/A')} rank={rank} "
                        f"iteration={self.current_iteration + 1} status={status} "
                        f"result={_format_log_value(result)} "
                        f"message='{message}'\n"
                    )
            except Exception as e:
                logger.error(f"Could not log validation error! ({e})")

    @classmethod
    def get_skipped_iterations_from_tracker_file(cls, tracker_file_name: str) -> list[int]:
        """Get list of iterations to skip from results recorded in tracker file. If an
        "abnormality" (e.g., NaN or infinity in gradient) is seen more than once on a
        given rank and iteration, the corresponding iteration is skipped.

        Args:
            tracker_file_name (str): Name of tracker file.

        Returns:
            list[int]: List of iterations to skip.
        """
        iterations_to_potentially_skip: set[int] = set()
        iterations_to_ignore: set[int] = set()
        iterations_seen: set[Tuple[int, int]] = set()
        iterations_seen_by_job: dict[str, dict[int, set]] = {}

        regex = (
            r"ts=.+ node=.+ device=.+ jobID=(.+) rank=(.+) iteration=(.+) status=(.+) "
            f"result=.+ message=.+"
        )
        try:
            with open(tracker_file_name, "r") as f:
                for line in f.readlines():
                    match = re.search(regex, line)
                    if match:
                        job = str(match[1])
                        rank = int(match[2])
                        iteration = int(match[3])
                        status = str(match[4]).split(".")[-1].upper()
                        # Skip an iteration if:
                        # - Reruns were disabled and it has failed on the same rank twice.
                        # or
                        # - Reruns were enabled and it was reproducible on the 2nd rerun
                        if status in [
                            "RERUN_DISABLED",
                            "FIRST_RERUN_REPRODUCIBLE",
                            "SECOND_RERUN_REPRODUCIBLE",
                        ]:
                            if (rank, iteration) in iterations_seen:
                                iterations_to_potentially_skip.add(iteration)
                            iterations_seen.add((rank, iteration))
                            if job not in iterations_seen_by_job:
                                iterations_seen_by_job[job] = {}
                            if iteration not in iterations_seen_by_job[job]:
                                iterations_seen_by_job[job][iteration] = set()
                            iterations_seen_by_job[job][iteration].add(rank)
                            if len(iterations_seen_by_job[job][iteration]) > 1:
                                iterations_to_ignore.add(iteration)
        except Exception as e:
            log_single_rank(
                logger, logging.ERROR, f"Could not parse iterations to skip in tracker file! ({e})"
            )
        iterations_to_skip = sorted(iterations_to_potentially_skip - iterations_to_ignore)
        log_single_rank(
            logger,
            logging.WARNING,
            f"Will skip these iterations from tracker file: {iterations_to_skip}",
        )
        if len(iterations_to_ignore) > 0:
            log_single_rank(
                logger,
                logging.WARNING,
                "Will not skip these iterations due to multiple rank errors: "
                f"{sorted(iterations_to_ignore)}",
            )
        return iterations_to_skip


class RerunDataIterator:
    """A wrapper class for data iterators that adds replay capability.

    Args:
        iterable: data iterator that needs the replay capability.
        make_iterable: if set, iterator is created by calling iter() on iterable.

    The RerunState class below uses the rewind capability to replay all the microbatches
    fetched during an iteration.

    Example usage:

        class MyDataIterator:
            ...

        data_iterator = MyDataIterator(...)
        replay_data_iterator = RerunDataIterator(data_iterator)
    """

    def __init__(self, iterable: Iterable[Any]) -> None:
        self.iterable: Iterable[Any] = iterable
        self.saved_microbatches: list[Any] = []
        self.replaying: bool = False
        self.replay_pos: int = 0

    def __next__(self) -> Any:
        """__next__ method override adding replay capability."""

        if self.replaying:
            # we should not read past the saved batches if execution is deterministic,
            # as the number of calls to get_batch() should remain the same across reruns
            assert len(self.saved_microbatches) > self.replay_pos, "No more batches to replay"
            n = self.saved_microbatches[self.replay_pos]
            self.replay_pos += 1
            return n
        n = next(self.iterable)
        if get_rerun_state_machine().get_mode() != RerunMode.DISABLED:
            # Shallow-copy so downstream dict-entry mutations do not
            # corrupt the saved snapshot used for replay.
            self.saved_microbatches.append(copy.copy(n))
        return n

    def rewind(self) -> None:
        """Method to rewind the data iterator to the first microbatch of the iteration."""

        self.replaying = True
        self.replay_pos = 0

    def advance(self) -> None:
        """Method to drop all the buffered microbatches and jump to the next iteration."""

        self.replaying = False
        self.saved_microbatches = []

    def state_dict(self) -> SerializableStateType:
        """Method to capture the state of the iterator as a serializable dict."""

        return {
            "saved_microbatches": self.saved_microbatches,
            "replaying": self.replaying,
            "replay_pos": self.replay_pos,
        }

    def load_state_dict(self, state_dict: SerializableStateType) -> None:
        """Method to restore the state saved as a serializable dict."""

        self.saved_microbatches = state_dict["saved_microbatches"]
        self.replaying = state_dict["replaying"]
        self.replay_pos = state_dict["replay_pos"]


class QuickStats:
    """Simple class to keep track of distribution of a statistic.

    Args:
        max_size: maximum number of samples to keep.
    """

    def __init__(self, max_size: int = 100000) -> None:
        self.samples: list[float] = []
        self.pos: int = 0
        self.zero_cnt: int = 0
        self.max: float = 0.0
        self.max_size: int = max_size

    def record(self, data: float) -> None:
        """Record a new sample."""

        if data == 0.0:
            self.zero_cnt += 1
        else:
            if self.pos < self.max_size:
                self.samples.append(data)
            else:
                self.samples[self.pos % self.max_size] = data
            self.pos += 1
            if data > self.max:
                self.max = data

    def combine(self, others: list["QuickStats"]) -> None:
        """Append the samples from multiple instances into one object."""

        if len(others) == 0:
            return
        n = len(self.samples) + sum(len(o.samples) for o in others)
        if n <= self.max_size:
            for o in others:
                self.samples.extend(o.samples)
            self.pos = n
        self.zero_cnt += sum(o.zero_cnt for o in others)
        self.max = max(self.max, max(o.max for o in others))

    def reset(self) -> None:
        """Forget all data."""

        self.samples = []
        self.pos = 0
        self.zero_cnt = 0
        self.max = 0.0

    def print_stats(self) -> str:
        """Return a string describing the data distribution."""

        self.samples.sort()
        z = self.zero_cnt
        n = len(self.samples)
        if n > 0:
            t = z + n
            s = sum(self.samples)
            a = s / t
            ps = {}
            for p in [0.5, 0.9, 0.99, 0.999]:
                ps[p] = f"{self.samples[int(t * p) - z]:.3E}" if int(t * p) - z >= 0 else "0.0"
            mx = self.max
            return (
                f"{t:,}/{z:,} total/identical samples, rel. variability: avg= {a:.3E}, "
                f"p50= {ps[0.5]}, p90= {ps[0.9]}, p99= {ps[0.99]}, p99.9= {ps[0.999]}, "
                f"max: {mx:.3E}"
            )
        else:
            return f"{z:,} samples, all identical"

    def __getstate_(self) -> Any:
        """Pickle method, used by torch.distributed.gather_object."""

        return vars(self)

    def __setstate(self, state: Any) -> Any:
        """Unpickle method, used by torch.distributed.gather_object."""

        self.samples = state["samples"]
        self.pos = state["pos"]
        self.zero_cnt = state["zero_cnt"]
        self.max = state["max"]


class RerunErrorInjector:
    """A class to manage error injection into the rerun state machine."""

    _ERROR_NAMES: dict[RerunDiagnostic, str] = {
        RerunDiagnostic.CORRECT_RESULT: "Expected result",
        RerunDiagnostic.TRANSIENT_ERROR: "Transient error",
        RerunDiagnostic.PERSISTENT_ERROR: "Persistent error",
    }

    def __init__(
        self,
        error_injection_rate: int = 0,
        error_injection_type: RerunDiagnostic = RerunDiagnostic.TRANSIENT_ERROR,
    ) -> None:
        assert isinstance(
            error_injection_type, RerunDiagnostic
        ), "Injected result type must be a valid RerunDiagnostic"
        self.error_injection_rate: int = error_injection_rate
        self.error_injection_type: RerunDiagnostic = error_injection_type
        self.should_inject_errors: bool = error_injection_rate > 0
        self.injected_error_type: Optional[RerunDiagnostic] = (
            None  # set to a non-None value when a result is injected
        )

    def maybe_inject(self) -> bool:
        """Method that decides whether to inject an error."""

        # Do not inject an error if error injection is turned off or if an error was
        # already injected in this iteration.
        if not self.should_inject_errors or self.injected_error_type is not None:
            return False
        r: int = (
            random.randint(0, self.error_injection_rate - 1) + safe_get_rank()
        ) % self.error_injection_rate
        if r != 0:
            return False
        self.injected_error_type = self.error_injection_type
        logger.warning(
            f"Injecting error type {RerunErrorInjector._ERROR_NAMES[self.error_injection_type]}"
        )
        return True

    def maybe_miscompare(
        self,
        comparison_func: Callable[[Any, Any], float],
        initial_result: Any,
        result: Any,
        state: RerunState,
    ) -> float:
        """Method that introduces mismatching results during reruns when an error is injected.

        When no error is injected, this method defers to the user-provided comparison function.
        When an error is injected, it returns matching or mismatching results depending on the type
        of error being injected and on the re-run state."""

        if self.injected_error_type is None:
            return comparison_func(initial_result, result)
        # On the first re-run, return a different results and mark the injection processed when
        # injecting an irreproducible result.
        if state == RerunState.RERUNNING_IN_PLACE:
            if self.injected_error_type == RerunDiagnostic.TRANSIENT_ERROR:
                self.injected_error_type = None
                return COMPARISON_MISMATCH
            else:
                return COMPARISON_MATCH
        # On the second re-run, mark the injection processed and, when injecting a mismatching
        # result return a different result.
        elif state == RerunState.RERUNNING_FROM_CHECKPOINT:
            if self.injected_error_type == RerunDiagnostic.PERSISTENT_ERROR:
                self.injected_error_type = None
                return COMPARISON_MISMATCH
            elif self.injected_error_type == RerunDiagnostic.CORRECT_RESULT:
                self.injected_error_type = None
                return COMPARISON_MATCH
            else:
                raise RuntimeError("Should not be here")
        else:
            raise RuntimeError("Should not be here")

    def state_dict(self) -> SerializableStateType:
        """Method to capture the state of the error injector as a serializable dict."""

        return {
            "error_injection_rate": self.error_injection_rate,
            "error_injection_type": self.error_injection_type,
            # No need to checkpoint should_inject_errors (inferred from error_injection_rate).
            "injected_error_type": self.injected_error_type,
        }

    def load_state_dict(self, state_dict: SerializableStateType) -> None:
        """Method to restore the state saved as a serializable dict."""

        self.error_injection_rate = state_dict["error_injection_rate"]
        self.error_injection_type = state_dict["error_injection_type"]
        self.should_inject_errors = self.error_injection_rate > 0
        self.injected_error_type = state_dict["injected_error_type"]


@copy_signature(RerunStateMachine.__init__, handle_first_src_param='skip')
def initialize_rerun_state_machine(*args, **kwargs) -> None:
    """Helper function to initialize the rerun machine instance.

    Check the RerunStateMachine class for the details.
    """

    rerun_state_machine: RerunStateMachine = RerunStateMachine(*args, **kwargs)
    _set_rerun_state_machine(rerun_state_machine)


def destroy_rerun_state_machine() -> None:
    """Helper function to shut down the rerun machine instance."""

    global _GLOBAL_RERUN_STATE_MACHINE
    _GLOBAL_RERUN_STATE_MACHINE = None


def get_rerun_state_machine() -> RerunStateMachine:
    """Helper function to return the singleton instance of the rerun machine."""

    if _GLOBAL_RERUN_STATE_MACHINE is None:
        log_single_rank(logger, logging.WARNING, "Implicit initialization of Rerun State Machine!")
        initialize_rerun_state_machine()
        assert _GLOBAL_RERUN_STATE_MACHINE is not None
    return _GLOBAL_RERUN_STATE_MACHINE


def _set_rerun_state_machine(rerun_state_machine) -> None:
    """Internal function to set the singleton instance of the rerun machine."""

    global _GLOBAL_RERUN_STATE_MACHINE
    assert _GLOBAL_RERUN_STATE_MACHINE is None, "Rerun state machine is already initialized"
    _GLOBAL_RERUN_STATE_MACHINE = rerun_state_machine


_EXACT_IMMUTABLE_SCALAR_TYPES = (int, float, bool, str, bytes, type(None))
_EXACT_TENSOR_TYPES = (torch.Tensor, torch.nn.Parameter)
_SAFE_NUMPY_DTYPE_TYPES = (
    np.bool_,
    np.int8,
    np.int16,
    np.int32,
    np.int64,
    np.longlong,
    np.uint8,
    np.uint16,
    np.uint32,
    np.uint64,
    np.ulonglong,
    np.float16,
    np.float32,
    np.float64,
    np.longdouble,
    np.complex64,
    np.complex128,
    np.clongdouble,
    np.bytes_,
    np.str_,
    np.void,
    np.datetime64,
    np.timedelta64,
)
_EXACT_MAPPING_KEY_LEAF_TYPES = (
    int,
    float,
    bool,
    str,
    bytes,
    type(None),
    torch.Tensor,
    torch.nn.Parameter,
)
_EXACT_MAPPING_TYPES = (dict, collections.OrderedDict, collections.defaultdict)
_SAFE_DEFAULT_FACTORIES = (
    list,
    dict,
    set,
    frozenset,
    tuple,
    int,
    float,
    str,
    bytes,
    bool,
    collections.OrderedDict,
    collections.deque,
)
_BASIC_NON_PYTREE_TYPES = (
    dict,
    list,
    tuple,
    collections.OrderedDict,
    collections.defaultdict,
    collections.deque,
)
_FORBIDDEN_NAMEDTUPLE_DUNDERS = (
    "__getattribute__",
    "__getattr__",
    "__iter__",
    "__len__",
    "__length_hint__",
    "__getitem__",
    "__eq__",
    "__ne__",
    "__hash__",
    "__bool__",
    "__contains__",
    "__reversed__",
    "__str__",
    "__format__",
    "__lt__",
    "__le__",
    "__gt__",
    "__ge__",
    "__del__",
)
_MAX_MAPPING_KEY_DEPTH = 64
_MAX_LOG_CHARS = 4096
_MAX_INT_LOG_BITS = 14000
_LOG_TRUNCATED_SUFFIX = "...<truncated>"
_MISSING_ATTR = object()
_MISSING_SAVED_RESULT = object()
_TYPE_DICT_GET = type.__dict__["__dict__"].__get__
_TYPE_MRO_GET = type.__dict__["__mro__"].__get__
_TYPE_NAME_GET = type.__dict__["__name__"].__get__


def _exact_type(value: Any) -> type:
    """Return exact `type(value)` via C builtin without invoking `__class__` descriptors."""
    return type(value)


def _safe_exact_str(value: str) -> str:
    """Return an exact `str` copy of `value` without invoking subclass hooks."""
    return str.__str__(value)


def _is_type_object(obj: Any) -> bool:
    """Return True if `obj` is a `type` (or metaclass subclass) without invoking `__class__`."""
    return issubclass(type(obj), type)


def _type_in_exact(value_type: type, allowed: tuple[type, ...]) -> bool:
    """Return True if `value_type` matches any type in `allowed` by pointer identity (`is`)."""
    for allowed_type in allowed:
        if value_type is allowed_type:
            return True
    return False


def _mapping_get_exact(mapping: Any, target: str) -> Any:
    """Look up exact `str` key `target` in a `MappingProxyType` or `dict` without `__eq__`."""
    items = dict.items(mapping) if type(mapping) is dict else mapping.items()
    for key, attr_val in items:
        if type(key) is str and key == target:
            return attr_val
    return _MISSING_ATTR


def _type_mro_defines_attr(cls: type, name: str) -> bool:
    """Return True if any base in `cls`'s C `tp_mro` defines exact key `name` in its `tp_dict`."""
    for base in _TYPE_MRO_GET(cls, type):
        base_dict = _TYPE_DICT_GET(base, type)
        if (
            type(base_dict) is types.MappingProxyType
            and _mapping_get_exact(base_dict, name) is not _MISSING_ATTR
        ):
            return True
    return False


def _get_pytree_node_entry(value_type: type) -> Any:
    """Return `_pytree.SUPPORTED_NODES` entry for `value_type` via pure `is` pointer identity."""
    for registered_type, entry in _pytree.SUPPORTED_NODES.items():
        if value_type is registered_type:
            return entry
    return None


def _is_safe_namedtuple_type(cls: type) -> bool:
    """Return True if `cls` is a standard namedtuple with unmodified tuple dunders and `_make`."""
    if type(cls) is not type:
        return False
    mro = _TYPE_MRO_GET(cls, type)
    if (
        type(mro) is not tuple
        or len(mro) != 3
        or mro[0] is not cls
        or mro[1] is not tuple
        or mro[2] is not object
    ):
        return False
    cls_dict = _TYPE_DICT_GET(cls, type)
    if type(cls_dict) is not types.MappingProxyType:
        return False
    slots: Any = _MISSING_ATTR
    fields: Any = _MISSING_ATTR
    raw_make: Any = _MISSING_ATTR
    for key, attr_val in cls_dict.items():
        if type(key) is not str:
            return False
        if key in _FORBIDDEN_NAMEDTUPLE_DUNDERS:
            return False
        if key == "__slots__":
            slots = attr_val
        elif key == "_fields":
            fields = attr_val
        elif key == "_make":
            raw_make = attr_val
    if type(slots) is not tuple or slots != ():
        return False
    if type(fields) is not tuple or not all(type(field) is str for field in fields):
        return False
    if type(raw_make) is not classmethod:
        return False
    make_fn = object.__getattribute__(raw_make, "__func__")
    return (
        type(make_fn) is types.FunctionType
        and type(make_fn.__module__) is str
        and make_fn.__module__ == "collections"
        and make_fn.__code__.co_varnames[:3] == ("cls", "iterable", "result")
    )


def _is_safe_default_factory(factory: Any) -> bool:
    """Return True if `factory` is None or an allowlisted side-effect-free built-in type."""
    return factory is None or (
        type(factory) is type and _type_in_exact(factory, _SAFE_DEFAULT_FACTORIES)
    )


def _is_safe_ndarray_dtype(
    dtype: np.dtype,
    _depth: int = 0,
    _state: Optional[tuple[dict[int, int], dict[int, int], set[int], set[int], list[Any]]] = None,
) -> bool:
    """Return True if `dtype` uses only allowlisted NumPy scalar types and exact-`str` fields."""
    if _state is None:
        heights: dict[int, int] = {}
        failed_heights: dict[int, int] = {}
        unsafe_ids: set[int] = set()
        active: set[int] = set()
        keepalive: list[Any] = []
    else:
        heights, failed_heights, unsafe_ids, active, keepalive = _state

    if not issubclass(type(dtype), np.dtype):
        return False

    obj_id = id(dtype)
    if obj_id in unsafe_ids:
        return False
    if _depth >= _MAX_MAPPING_KEY_DEPTH:
        return False
    remaining = _MAX_MAPPING_KEY_DEPTH - _depth
    cached_height = heights.get(obj_id)
    if cached_height is not None:
        return cached_height < remaining
    if failed_heights.get(obj_id, -1) >= remaining:
        return False
    if obj_id in active:
        unsafe_ids.add(obj_id)
        keepalive.append(dtype)
        return False

    keepalive.append(dtype)
    dtype_type = dtype.type
    if (
        type(dtype_type) is not type
        or not _type_in_exact(dtype_type, _SAFE_NUMPY_DTYPE_TYPES)
        or dtype.hasobject
        or type(dtype.name) is not str
        or type(dtype.kind) is not str
    ):
        unsafe_ids.add(obj_id)
        return False

    max_child_height = -1
    subdtype = dtype.subdtype
    if subdtype is not None:
        if type(subdtype) is not tuple or len(subdtype) != 2:
            unsafe_ids.add(obj_id)
            return False
        base_dtype, shape = subdtype
        if type(shape) is not tuple or not all(type(dim) is int for dim in shape):
            unsafe_ids.add(obj_id)
            return False
        if not issubclass(type(base_dtype), np.dtype):
            unsafe_ids.add(obj_id)
            return False
        base_dtype_id = id(base_dtype)
        base_h = heights.get(base_dtype_id)
        if base_h is not None:
            if base_h >= _MAX_MAPPING_KEY_DEPTH - (_depth + 1):
                if remaining > failed_heights.get(obj_id, 0):
                    failed_heights[obj_id] = remaining
                return False
        else:
            if not _is_safe_ndarray_dtype(
                base_dtype, _depth + 1, (heights, failed_heights, unsafe_ids, active, keepalive)
            ):
                if base_dtype_id in unsafe_ids:
                    unsafe_ids.add(obj_id)
                elif obj_id not in unsafe_ids and remaining > failed_heights.get(obj_id, 0):
                    failed_heights[obj_id] = remaining
                return False
            base_h = heights.get(base_dtype_id, 0)
        max_child_height = base_h

    if dtype.names is not None or dtype.fields is not None:
        if type(dtype.names) is not tuple or type(dtype.fields) is not types.MappingProxyType:
            unsafe_ids.add(obj_id)
            return False
        if not all(type(name) is str for name in dtype.names):
            unsafe_ids.add(obj_id)
            return False
        fields_items = list(types.MappingProxyType.items(dtype.fields))
        for field_key, field_tuple in fields_items:
            if (
                type(field_key) is not str
                or type(field_tuple) is not tuple
                or len(field_tuple) < 2
                or type(field_tuple[1]) is not int
                or (
                    len(field_tuple) >= 3
                    and field_tuple[2] is not None
                    and type(field_tuple[2]) is not str
                )
            ):
                unsafe_ids.add(obj_id)
                return False

        active.add(obj_id)
        for _field_key, field_tuple in fields_items:
            field_dtype = field_tuple[0]
            if not issubclass(type(field_dtype), np.dtype):
                active.discard(obj_id)
                unsafe_ids.add(obj_id)
                return False
            field_dtype_id = id(field_dtype)
            child_h = heights.get(field_dtype_id)
            if child_h is not None:
                if child_h >= _MAX_MAPPING_KEY_DEPTH - (_depth + 1):
                    active.discard(obj_id)
                    if remaining > failed_heights.get(obj_id, 0):
                        failed_heights[obj_id] = remaining
                    return False
            else:
                if not _is_safe_ndarray_dtype(
                    field_dtype,
                    _depth + 1,
                    (heights, failed_heights, unsafe_ids, active, keepalive),
                ):
                    active.discard(obj_id)
                    if field_dtype_id in unsafe_ids:
                        unsafe_ids.add(obj_id)
                    elif obj_id not in unsafe_ids and remaining > failed_heights.get(obj_id, 0):
                        failed_heights[obj_id] = remaining
                    return False
                child_h = heights.get(field_dtype_id, 0)
            if child_h > max_child_height:
                max_child_height = child_h
        active.discard(obj_id)

    heights[obj_id] = 0 if max_child_height < 0 else 1 + max_child_height
    return True


def _is_safe_mapping_key(
    key: Any,
    _depth: int = 0,
    _safe_heights: Optional[dict[int, int]] = None,
    _failed_heights: Optional[dict[int, int]] = None,
    _unsafe_ids: Optional[set[int]] = None,
    _active: Optional[set[int]] = None,
) -> bool:
    """Return True if `key` contains only exact built-in/tensor leaves (or safe tuples of them)."""
    if _safe_heights is None:
        _safe_heights = {}
    if _failed_heights is None:
        _failed_heights = {}
    if _unsafe_ids is None:
        _unsafe_ids = set()
    if _active is None:
        _active = set()

    obj_id = id(key)
    if obj_id in _unsafe_ids:
        return False
    if _depth >= _MAX_MAPPING_KEY_DEPTH:
        return False
    key_type = _exact_type(key)
    if _type_in_exact(key_type, _EXACT_MAPPING_KEY_LEAF_TYPES):
        return True
    if key_type is not tuple and not _is_safe_namedtuple_type(key_type):
        _unsafe_ids.add(obj_id)
        return False

    remaining = _MAX_MAPPING_KEY_DEPTH - _depth
    cached_height = _safe_heights.get(obj_id)
    if cached_height is not None:
        return cached_height < remaining
    if _failed_heights.get(obj_id, -1) >= remaining:
        return False
    if obj_id in _active:
        _unsafe_ids.add(obj_id)
        return False

    if key_type is tuple:
        length = tuple.__len__(key)
    else:
        fields = _mapping_get_exact(_TYPE_DICT_GET(key_type, type), "_fields")
        if type(fields) is not tuple or tuple.__len__(key) != len(fields):
            _unsafe_ids.add(obj_id)
            return False
        length = len(fields)

    if length == 0:
        _safe_heights[obj_id] = 0
        return True

    _active.add(obj_id)
    max_child_height = -1
    for idx in range(length):
        child = tuple.__getitem__(key, idx)
        if not _is_safe_mapping_key(
            child, _depth + 1, _safe_heights, _failed_heights, _unsafe_ids, _active
        ):
            _active.discard(obj_id)
            if id(child) in _unsafe_ids:
                _unsafe_ids.add(obj_id)
            elif obj_id not in _unsafe_ids and remaining > _failed_heights.get(obj_id, 0):
                _failed_heights[obj_id] = remaining
            return False
        child_height = _safe_heights.get(id(child), 0)
        if child_height > max_child_height:
            max_child_height = child_height
    _active.discard(obj_id)
    _safe_heights[obj_id] = 1 + max_child_height
    return True


def _all_safe_mapping_keys(mapping: dict) -> bool:
    """Return True if every key in an exact standard mapping passes `_is_safe_mapping_key`."""
    safe_heights: dict[int, int] = {}
    failed_heights: dict[int, int] = {}
    unsafe_ids: set[int] = set()
    active: set[int] = set()
    return all(
        _is_safe_mapping_key(key, 0, safe_heights, failed_heights, unsafe_ids, active)
        for key in dict.__iter__(mapping)
    )


def _ordered_keys_match_by_identity(obj: collections.OrderedDict, expected_keys: list[Any]) -> bool:
    """Verify `OrderedDict` key order purely via C `OrderedDict.__iter__` and `is` identity."""
    return dict.__len__(obj) == len(expected_keys) and all(
        actual_key is expected_key
        for actual_key, expected_key in zip(collections.OrderedDict.__iter__(obj), expected_keys)
    )


def _get_real_instance_dict(value: Any, value_type: type) -> Optional[dict]:
    """Return the C-level instance `__dict__` without invoking `@property __dict__`."""
    for base in _TYPE_MRO_GET(value_type, type):
        base_dict = _TYPE_DICT_GET(base, type)
        if type(base_dict) is not types.MappingProxyType:
            continue
        descr = _mapping_get_exact(base_dict, "__dict__")
        if descr is not _MISSING_ATTR:
            if type(descr) is not types.GetSetDescriptorType:
                return None
            try:
                inst_dict = descr.__get__(value, value_type)
            except AttributeError:
                return None
            return inst_dict if type(inst_dict) is dict else None
    return None


def _has_tensor_instance_dict_attrs(value: torch.Tensor, value_type: type) -> bool:
    """Return True unless `value` is confirmed to have an empty native C-level `__dict__`."""
    inst_dict = _get_real_instance_dict(value, value_type)
    return inst_dict is None or bool(inst_dict)


def _format_safe_tensor(value: torch.Tensor, value_type: type) -> str:
    """Format an exact Tensor/Parameter via unbound C descriptors without calling `str`."""
    safe_type_name = _safe_exact_str(_TYPE_NAME_GET(value_type, type))
    dtype = torch.Tensor.dtype.__get__(value, torch.Tensor)
    try:
        size = tuple(torch.Tensor.size(value))
    except RuntimeError:
        return f"{safe_type_name}(dtype={dtype})"
    return f"{safe_type_name}(size={size}, dtype={dtype})"


def _format_safe_ndarray(value: np.ndarray) -> str:
    """Format an exact `np.ndarray` via unbound C descriptors without calling `str`/`repr`."""
    shape = tuple(np.ndarray.shape.__get__(value, np.ndarray))
    dtype = np.ndarray.dtype.__get__(value, np.ndarray)
    dtype_type = dtype.type
    if (
        type(dtype_type) is type
        and (_type_in_exact(dtype_type, _SAFE_NUMPY_DTYPE_TYPES) or dtype_type is np.object_)
        and dtype.names is None
        and dtype.subdtype is None
        and dtype.fields is None
        and type(dtype.name) is str
    ):
        safe_dtype = _safe_exact_str(dtype.name)
    else:
        safe_dtype = f"{_safe_exact_str(dtype.kind)}{dtype.itemsize}"
    return f"ndarray(shape={shape}, dtype={safe_dtype})"


def _format_safe_default_factory(factory: Any) -> str:
    """Format a `defaultdict` `default_factory` without invoking custom `__repr__`."""
    if factory is None:
        return "None"
    if _is_safe_default_factory(factory):
        return _safe_exact_str(_TYPE_NAME_GET(factory, type))
    return f"<{_safe_exact_str(_TYPE_NAME_GET(type(factory), type))}>"


def _append_log(out: list[str], text: str, budget: list[int]) -> bool:
    """Append `text` to `out` within `budget[0]`; return True once budget is exhausted."""
    if budget[0] < 0:
        return True
    if budget[0] == 0:
        out.append(_LOG_TRUNCATED_SUFFIX)
        budget[0] = -1
        return True
    if len(text) <= budget[0]:
        out.append(text)
        budget[0] -= len(text)
        return False
    out.append(text[: budget[0]])
    out.append(_LOG_TRUNCATED_SUFFIX)
    budget[0] = -1
    return True


def _scan_unsafe_ordered_dict(
    value: Any,
    active_ancestors: set[int],
    safe_heights: dict[int, int],
    failed_depths: dict[int, int],
    depth: int,
) -> bool:
    """Recursive worker for `_contains_unsafe_ordered_dict` with failed-depth memoization."""
    if depth >= _MAX_MAPPING_KEY_DEPTH:
        return True
    value_type = type(value)
    if _type_in_exact(value_type, _EXACT_IMMUTABLE_SCALAR_TYPES):
        return False
    if _type_in_exact(value_type, _EXACT_TENSOR_TYPES):
        return _has_tensor_instance_dict_attrs(value, value_type)
    if value_type is np.ndarray:
        return not _is_safe_ndarray_dtype(np.ndarray.dtype.__get__(value, np.ndarray))

    obj_id = id(value)
    if obj_id in active_ancestors:
        return True
    remaining = _MAX_MAPPING_KEY_DEPTH - depth
    cached_height = safe_heights.get(obj_id)
    if cached_height is not None:
        return cached_height >= remaining
    failed_depth = failed_depths.get(obj_id)
    if failed_depth is not None and depth >= failed_depth:
        return True

    def _record_failure() -> bool:
        prev_failed = failed_depths.get(obj_id)
        if prev_failed is None or depth < prev_failed:
            failed_depths[obj_id] = depth
        return True

    if value_type is collections.OrderedDict:
        if not _all_safe_mapping_keys(value):
            return _record_failure()
        active_ancestors.add(obj_id)
        try:
            max_child_height = -1
            for key, val in dict.items(value):
                if _scan_unsafe_ordered_dict(
                    key, active_ancestors, safe_heights, failed_depths, depth + 1
                ):
                    return _record_failure()
                key_h = safe_heights.get(id(key), 0)
                if key_h > max_child_height:
                    max_child_height = key_h
                if _scan_unsafe_ordered_dict(
                    val, active_ancestors, safe_heights, failed_depths, depth + 1
                ):
                    return _record_failure()
                val_h = safe_heights.get(id(val), 0)
                if val_h > max_child_height:
                    max_child_height = val_h
        finally:
            active_ancestors.discard(obj_id)
        safe_heights[obj_id] = 0 if max_child_height < 0 else 1 + max_child_height
        return False

    if value_type is list or value_type is tuple:
        active_ancestors.add(obj_id)
        try:
            max_child_height = -1
            iter_items = (
                list.__iter__(value)
                if value_type is list
                else (tuple.__getitem__(value, idx) for idx in range(tuple.__len__(value)))
            )
            for item in iter_items:
                if _scan_unsafe_ordered_dict(
                    item, active_ancestors, safe_heights, failed_depths, depth + 1
                ):
                    return _record_failure()
                item_h = safe_heights.get(id(item), 0)
                if item_h > max_child_height:
                    max_child_height = item_h
        finally:
            active_ancestors.discard(obj_id)
        safe_heights[obj_id] = 0 if max_child_height < 0 else 1 + max_child_height
        return False

    if value_type is collections.deque:
        active_ancestors.add(obj_id)
        try:
            max_child_height = -1
            for item in collections.deque.__iter__(value):
                if _scan_unsafe_ordered_dict(
                    item, active_ancestors, safe_heights, failed_depths, depth + 1
                ):
                    return _record_failure()
                item_h = safe_heights.get(id(item), 0)
                if item_h > max_child_height:
                    max_child_height = item_h
        finally:
            active_ancestors.discard(obj_id)
        safe_heights[obj_id] = 0 if max_child_height < 0 else 1 + max_child_height
        return False

    if _is_safe_namedtuple_type(value_type):
        active_ancestors.add(obj_id)
        try:
            max_child_height = -1
            for idx in range(tuple.__len__(value)):
                item = tuple.__getitem__(value, idx)
                if _scan_unsafe_ordered_dict(
                    item, active_ancestors, safe_heights, failed_depths, depth + 1
                ):
                    return _record_failure()
                item_h = safe_heights.get(id(item), 0)
                if item_h > max_child_height:
                    max_child_height = item_h
        finally:
            active_ancestors.discard(obj_id)
        safe_heights[obj_id] = 0 if max_child_height < 0 else 1 + max_child_height
        return False

    if value_type is dict or value_type is collections.defaultdict:
        if value_type is collections.defaultdict and not _is_safe_default_factory(
            collections.defaultdict.default_factory.__get__(value, collections.defaultdict)
        ):
            return _record_failure()
        active_ancestors.add(obj_id)
        try:
            max_child_height = -1
            for key, val in dict.items(value):
                if _scan_unsafe_ordered_dict(
                    key, active_ancestors, safe_heights, failed_depths, depth + 1
                ):
                    return _record_failure()
                key_h = safe_heights.get(id(key), 0)
                if key_h > max_child_height:
                    max_child_height = key_h
                if _scan_unsafe_ordered_dict(
                    val, active_ancestors, safe_heights, failed_depths, depth + 1
                ):
                    return _record_failure()
                val_h = safe_heights.get(id(val), 0)
                if val_h > max_child_height:
                    max_child_height = val_h
        finally:
            active_ancestors.discard(obj_id)
        safe_heights[obj_id] = 0 if max_child_height < 0 else 1 + max_child_height
        return False

    # Fail closed on non-allowlisted types so custom __str__/__repr__ cannot execute.
    return _record_failure()


def _contains_unsafe_ordered_dict(
    value: Any, active_ancestors: set[int], safe_heights: dict[int, int], depth: int = 0
) -> bool:
    """Return True if `value` is unsafe, cyclic, non-allowlisted, or reaches max depth."""
    return _scan_unsafe_ordered_dict(value, active_ancestors, safe_heights, {}, depth)


def _format_log_mapping_entries(
    items_iter: Any,
    entry_fmt: str,
    depth: int,
    safe_only: bool,
    budget: list[int],
    active_ancestors: set[int],
    out: list[str],
) -> None:
    """Format mapping `(key, value)` entries into `out` within `budget[0]`."""
    first = True
    for key, val in items_iter:
        if budget[0] < 0:
            return
        if not first and _append_log(out, ", ", budget):
            return
        first = False
        if entry_fmt == "od":
            if _append_log(out, "(", budget):
                return
            _format_log_value_bounded(key, depth + 1, safe_only, budget, active_ancestors, out)
            if budget[0] < 0:
                return
            if _append_log(out, ", ", budget):
                return
            _format_log_value_bounded(val, depth + 1, safe_only, budget, active_ancestors, out)
            if budget[0] < 0:
                return
            _append_log(out, ")", budget)
        else:
            _format_log_value_bounded(key, depth + 1, safe_only, budget, active_ancestors, out)
            if budget[0] < 0:
                return
            if _append_log(out, ": ", budget):
                return
            _format_log_value_bounded(val, depth + 1, safe_only, budget, active_ancestors, out)


def _format_log_value_bounded(
    value: Any,
    depth: int,
    safe_only: bool,
    budget: list[int],
    active_ancestors: set[int],
    out: list[str],
) -> None:
    """Format `value` iteratively into `out` within depth, active-path cycle, and char budget."""
    if budget[0] < 0:
        return
    value_type = type(value)
    if depth >= _MAX_MAPPING_KEY_DEPTH:
        _append_log(
            out, "OrderedDict(...)" if value_type is collections.OrderedDict else "...", budget
        )
        return
    if _type_in_exact(value_type, _EXACT_IMMUTABLE_SCALAR_TYPES):
        if value_type is int:
            if value.bit_length() > _MAX_INT_LOG_BITS:
                _append_log(out, "<int>", budget)
                return
            try:
                int_text = repr(value)
            except ValueError:
                int_text = "<int>"
            _append_log(out, int_text, budget)
            return
        _append_log(out, repr(value), budget)
        return
    if _type_in_exact(value_type, _EXACT_TENSOR_TYPES):
        text = (
            _format_safe_tensor(value, value_type)
            if (safe_only or _has_tensor_instance_dict_attrs(value, value_type))
            else str(value)
        )
        _append_log(out, text, budget)
        return
    if value_type is np.ndarray:
        _append_log(out, _format_safe_ndarray(value), budget)
        return

    is_container = (
        value_type is collections.OrderedDict
        or value_type is list
        or value_type is tuple
        or value_type is collections.deque
        or value_type is dict
        or value_type is collections.defaultdict
        or _is_safe_namedtuple_type(value_type)
    )
    if not is_container:
        text = f"<{_safe_exact_str(_TYPE_NAME_GET(value_type, type))}>" if safe_only else str(value)
        _append_log(out, text, budget)
        return

    obj_id = id(value)
    if obj_id in active_ancestors:
        if value_type is collections.OrderedDict:
            marker = "OrderedDict(...)"
        elif value_type is list:
            marker = "[...]"
        elif value_type is tuple:
            marker = "(...)"
        elif value_type is collections.deque:
            marker = "deque([...])"
        elif value_type is dict or value_type is collections.defaultdict:
            marker = "{...}"
        else:
            marker = f"{_safe_exact_str(_TYPE_NAME_GET(value_type, type))}(...)"
        _append_log(out, marker, budget)
        return

    active_ancestors.add(obj_id)
    try:
        if value_type is collections.OrderedDict:
            if dict.__len__(value) == 0:
                _append_log(out, "OrderedDict()", budget)
                return
            if _append_log(out, "OrderedDict([", budget):
                return
            if _all_safe_mapping_keys(value):
                try:
                    items_iter: Any = collections.OrderedDict.items(value)
                except RuntimeError:
                    items_iter = dict.items(value)
            else:
                items_iter = dict.items(value)
            _format_log_mapping_entries(
                items_iter, "od", depth, safe_only, budget, active_ancestors, out
            )
            if budget[0] < 0:
                return
            _append_log(out, "])", budget)
            return

        if value_type is list:
            if _append_log(out, "[", budget):
                return
            for idx, item in enumerate(list.__iter__(value)):
                if idx > 0 and _append_log(out, ", ", budget):
                    return
                _format_log_value_bounded(item, depth + 1, safe_only, budget, active_ancestors, out)
                if budget[0] < 0:
                    return
            _append_log(out, "]", budget)
            return

        if value_type is tuple:
            if _append_log(out, "(", budget):
                return
            length = tuple.__len__(value)
            for idx in range(length):
                if idx > 0 and _append_log(out, ", ", budget):
                    return
                _format_log_value_bounded(
                    tuple.__getitem__(value, idx),
                    depth + 1,
                    safe_only,
                    budget,
                    active_ancestors,
                    out,
                )
                if budget[0] < 0:
                    return
            if length == 1:
                _append_log(out, ",)", budget)
            else:
                _append_log(out, ")", budget)
            return

        if value_type is collections.deque:
            if _append_log(out, "deque([", budget):
                return
            for idx, item in enumerate(collections.deque.__iter__(value)):
                if idx > 0 and _append_log(out, ", ", budget):
                    return
                _format_log_value_bounded(item, depth + 1, safe_only, budget, active_ancestors, out)
                if budget[0] < 0:
                    return
            maxlen = collections.deque.maxlen.__get__(value, collections.deque)
            if maxlen is not None:
                _append_log(out, f"], maxlen={maxlen})", budget)
            else:
                _append_log(out, "])", budget)
            return

        if _is_safe_namedtuple_type(value_type):
            fields = _mapping_get_exact(_TYPE_DICT_GET(value_type, type), "_fields")
            type_name = _safe_exact_str(_TYPE_NAME_GET(value_type, type))
            length = tuple.__len__(value)
            if _append_log(out, f"{type_name}(", budget):
                return
            named = type(fields) is tuple and length == len(fields)
            for idx in range(length):
                if idx > 0 and _append_log(out, ", ", budget):
                    return
                if named:
                    if _append_log(out, f"{fields[idx]}=", budget):
                        return
                _format_log_value_bounded(
                    tuple.__getitem__(value, idx),
                    depth + 1,
                    safe_only,
                    budget,
                    active_ancestors,
                    out,
                )
                if budget[0] < 0:
                    return
            _append_log(out, ")", budget)
            return

        # Exact dict or collections.defaultdict.
        if value_type is collections.defaultdict:
            factory = collections.defaultdict.default_factory.__get__(
                value, collections.defaultdict
            )
            factory_str = _format_safe_default_factory(factory) if safe_only else repr(factory)
            if _append_log(out, f"defaultdict({factory_str}, {{", budget):
                return
        else:
            if _append_log(out, "{", budget):
                return
        _format_log_mapping_entries(
            dict.items(value), "dict", depth, safe_only, budget, active_ancestors, out
        )
        if budget[0] < 0:
            return
        _append_log(out, "})" if value_type is collections.defaultdict else "}", budget)
    finally:
        active_ancestors.discard(obj_id)


def _format_log_value(value: Any, _depth: int = 0, _has_unsafe_od: Optional[bool] = None) -> str:
    """Format `value` for logging with allowlist safety, depth/cycle caps, and strict char budget.

    Any exact `torch.Tensor` or `torch.nn.Parameter` that has a non-empty or non-native-dict
    C-level instance `__dict__` (as well as any tensor reached in safe mode) bypasses `str(value)`
    and formats via unbound C descriptors (`torch.Tensor.size` when supported, and
    `torch.Tensor.dtype.__get__`), avoiding arbitrary instance attribute dispatch inside
    `torch._tensor_str`. Exact `np.ndarray` instances unconditionally format via
    `_format_safe_ndarray` without invoking `str(value)` or `numpy.set_printoptions` formatters.
    Truncated output never exceeds `_MAX_LOG_CHARS`, and exact `int` values with
    `bit_length() > 14000` or exceeding `sys.get_int_max_str_digits()` format as `<int>`.
    """
    if _depth >= _MAX_MAPPING_KEY_DEPTH:
        return "OrderedDict(...)" if type(value) is collections.OrderedDict else "..."
    if _has_unsafe_od is None:
        _has_unsafe_od = _contains_unsafe_ordered_dict(value, set(), {})
    budget = [max(0, _MAX_LOG_CHARS - len(_LOG_TRUNCATED_SUFFIX))]
    out: list[str] = []
    _format_log_value_bounded(value, _depth, _has_unsafe_od, budget, set(), out)
    return "".join(out)


def _static_lookup_attr(value: Any, name: str) -> tuple[Any, bool]:
    """Statically locate `name` on `value`, returning `(attr, from_class)` without hooks."""
    value_type = type(value)
    class_attr: Any = _MISSING_ATTR
    for base in _TYPE_MRO_GET(value_type, type):
        base_dict = _TYPE_DICT_GET(base, type)
        if type(base_dict) is types.MappingProxyType:
            found = _mapping_get_exact(base_dict, name)
            if found is not _MISSING_ATTR:
                class_attr = found
                break

    if class_attr is not _MISSING_ATTR:
        class_attr_type = type(class_attr)
        if _type_mro_defines_attr(class_attr_type, "__set__") or _type_mro_defines_attr(
            class_attr_type, "__delete__"
        ):
            return (class_attr, True)

    inst_dict = _get_real_instance_dict(value, value_type)
    if inst_dict is not None:
        inst_val = _mapping_get_exact(inst_dict, name)
        if inst_val is not _MISSING_ATTR:
            return (inst_val, False)

    return (class_attr, class_attr is not _MISSING_ATTR)


def _resolve_snapshot_hook(value: Any) -> Optional[tuple[Callable[..., Any], tuple[Any, ...]]]:
    """Statically locate `_rerun_snapshot` without invoking `__getattr__` or `__getattribute__`.

    `_rerun_snapshot` hooks and custom descriptors belong to the trusted explicit-extension
    boundary: only standard runtime lookup/binding exceptions caught in `_snapshot_value` fall
    back to retaining the original object, while other errors raised by a hook (e.g.,
    `IndexError` or `OSError`) propagate unchanged.
    """
    raw, from_class = _static_lookup_attr(value, "_rerun_snapshot")
    if raw is _MISSING_ATTR or raw is None:
        return None
    if from_class:
        raw_type = type(raw)
        if raw_type is staticmethod:
            fn = object.__getattribute__(raw, "__func__")
            return (fn, ()) if callable(fn) and not _is_type_object(fn) else None
        if raw_type is classmethod:
            fn = object.__getattribute__(raw, "__func__")
            return (fn, (type(value),)) if callable(fn) and not _is_type_object(fn) else None
        if not callable(raw) or _is_type_object(raw):
            return None
        if _type_mro_defines_attr(raw_type, "__get__"):
            hook = raw.__get__(value, type(value))
            return (hook, ()) if callable(hook) and not _is_type_object(hook) else None
        return (raw, ())
    if not callable(raw) or _is_type_object(raw):
        return None
    return (raw, ())


def _snapshot_pytree_node(value: Any, memo: dict[int, Any], keepalive: list[Any]) -> Any:
    """Snapshot one level of an explicitly registered `torch.utils._pytree` container."""
    obj_id = id(value)
    if obj_id in memo:
        return memo[obj_id]
    value_type = _exact_type(value)
    try:
        leaves, treespec = _pytree.tree_flatten(value, is_leaf=lambda node: node is not value)
        cloned_leaves = [_snapshot_value(leaf, memo, keepalive) for leaf in leaves]
        cloned = _pytree.tree_unflatten(cloned_leaves, treespec)
        if _exact_type(cloned) is not value_type:
            return value
        actual_leaves, _ = _pytree.tree_flatten(cloned, is_leaf=lambda node: node is not cloned)
    except RecursionError:
        raise
    except (AttributeError, KeyError, NotImplementedError, TypeError, ValueError, RuntimeError):
        return value
    if len(actual_leaves) != len(cloned_leaves) or any(
        actual is not expected for actual, expected in zip(actual_leaves, cloned_leaves)
    ):
        return value
    if obj_id in memo:
        return memo[obj_id]
    memo[obj_id] = cloned
    keepalive.extend((value, cloned))
    return cloned


def _snapshot_exact_mapping(value: Any, memo: dict[int, Any], keepalive: list[Any]) -> Any:
    """Snapshot an exact `dict`, `OrderedDict`, or safe `defaultdict`, failing closed on hazards."""
    value_type = _exact_type(value)
    if value_type is collections.defaultdict and not _is_safe_default_factory(
        collections.defaultdict.default_factory.__get__(value, collections.defaultdict)
    ):
        return value
    if not _all_safe_mapping_keys(value):
        return value
    obj_id = id(value)
    if obj_id in memo:
        return memo[obj_id]

    if value_type is collections.OrderedDict:
        cloned: dict = collections.OrderedDict()
        setitem = collections.OrderedDict.__setitem__
        items_iter = collections.OrderedDict.items(value)
    elif value_type is collections.defaultdict:
        cloned = collections.defaultdict(
            collections.defaultdict.default_factory.__get__(value, collections.defaultdict)
        )
        setitem = dict.__setitem__
        items_iter = dict.items(value)
    else:
        cloned = {}
        setitem = dict.__setitem__
        items_iter = dict.items(value)

    seen_keys: list[Any] = []
    try:
        for raw_key, raw_val in items_iter:
            snap_val = _snapshot_value(raw_val, memo, keepalive)
            setitem(cloned, raw_key, snap_val)
            seen_keys.append(raw_key)
        if value_type is collections.OrderedDict:
            if not _ordered_keys_match_by_identity(cloned, seen_keys):
                return value
        elif dict.__len__(cloned) != len(seen_keys):
            return value
    except RecursionError:
        raise
    except RuntimeError:
        return value

    if obj_id in memo:
        return memo[obj_id]
    memo[obj_id] = cloned
    keepalive.extend((value, cloned))
    return cloned


def _snapshot_value(
    value: Any, memo: dict[int, Any], keepalive: list[Any], *, skip_hook: bool = False
) -> Any:
    """Recursively snapshot allowlisted exact types, retaining non-allowlisted objects by ref."""
    value_type = _exact_type(value)
    if _type_in_exact(value_type, _EXACT_IMMUTABLE_SCALAR_TYPES):
        return value
    if _type_in_exact(value_type, _EXACT_TENSOR_TYPES):
        obj_id = id(value)
        if obj_id in memo:
            return memo[obj_id]
        cloned_tensor: torch.Tensor = torch.Tensor.clone(torch.Tensor.detach(value))
        memo[obj_id] = cloned_tensor
        keepalive.extend((value, cloned_tensor))
        return cloned_tensor
    if value_type is np.ndarray:
        if not _is_safe_ndarray_dtype(np.ndarray.dtype.__get__(value, np.ndarray)):
            return value
        obj_id = id(value)
        if obj_id in memo:
            return memo[obj_id]
        cloned_array: np.ndarray = np.ndarray.copy(value)
        memo[obj_id] = cloned_array
        keepalive.extend((value, cloned_array))
        return cloned_array
    if value_type is list:
        obj_id = id(value)
        if obj_id in memo:
            return memo[obj_id]
        cloned_list: list[Any] = []
        memo[obj_id] = cloned_list
        keepalive.extend((value, cloned_list))
        for item in list.__iter__(value):
            cloned_list.append(_snapshot_value(item, memo, keepalive))
        return cloned_list
    if value_type is tuple:
        obj_id = id(value)
        if obj_id in memo:
            return memo[obj_id]
        cloned_tuple = tuple(
            _snapshot_value(tuple.__getitem__(value, idx), memo, keepalive)
            for idx in range(tuple.__len__(value))
        )
        if obj_id in memo:
            return memo[obj_id]
        memo[obj_id] = cloned_tuple
        keepalive.extend((value, cloned_tuple))
        return cloned_tuple
    if value_type is collections.deque:
        obj_id = id(value)
        if obj_id in memo:
            return memo[obj_id]
        maxlen = collections.deque.maxlen.__get__(value, collections.deque)
        cloned_deque: collections.deque[Any] = collections.deque(maxlen=maxlen)
        memo[obj_id] = cloned_deque
        keepalive.extend((value, cloned_deque))
        for item in collections.deque.__iter__(value):
            cloned_deque.append(_snapshot_value(item, memo, keepalive))
        return cloned_deque
    if _is_safe_namedtuple_type(value_type):
        obj_id = id(value)
        if obj_id in memo:
            return memo[obj_id]
        fields = _mapping_get_exact(_TYPE_DICT_GET(value_type, type), "_fields")
        if type(fields) is tuple and tuple.__len__(value) == len(fields):
            cloned_nt = tuple.__new__(
                value_type,
                tuple(
                    _snapshot_value(tuple.__getitem__(value, idx), memo, keepalive)
                    for idx in range(len(fields))
                ),
            )
            if obj_id in memo:
                return memo[obj_id]
            memo[obj_id] = cloned_nt
            keepalive.extend((value, cloned_nt))
            return cloned_nt
    if _type_in_exact(value_type, _EXACT_MAPPING_TYPES):
        return _snapshot_exact_mapping(value, memo, keepalive)
    if _type_in_exact(value_type, _BASIC_NON_PYTREE_TYPES):
        return value
    if _get_pytree_node_entry(value_type) is not None:
        return _snapshot_pytree_node(value, memo, keepalive)
    if not skip_hook:
        try:
            hook_entry = _resolve_snapshot_hook(value)
            if hook_entry is None:
                return value
            hook_fn, hook_args = hook_entry
            replacement = hook_fn(*hook_args)
        except (
            AttributeError,
            KeyError,
            NotImplementedError,
            TypeError,
            ValueError,
            RuntimeError,
            RecursionError,
        ):
            return value
        if replacement is value:
            return value
        keepalive.append(replacement)
        return _snapshot_value(replacement, memo, keepalive, skip_hook=True)
    return value


def _snapshot_result(result: Any) -> Any:
    """Detach and clone tensors and NumPy arrays across allowlisted containers.

    Supported exact types are isolated recursively:
    - Exact immutable scalars (`int`, `float`, `bool`, `str`, `bytes`, `None`).
    - Exact `torch.Tensor` and `torch.nn.Parameter` (detached and cloned via unbound
      `torch.Tensor.detach` / `torch.Tensor.clone`, preserving shared leaf identity within a
      single snapshot and bypassing shadowed instance attributes; `_compare_floats` likewise
      reads exact `Tensor`/`Parameter` scalars via unbound `torch.Tensor.item`).
    - Exact `np.ndarray` whose dtype passes bounded recursive `_is_safe_ndarray_dtype` validation
      (verified first against the exact built-in NumPy scalar whitelist `_SAFE_NUMPY_DTYPE_TYPES`
      before reading `dtype.name`, with no Python objects, exact `str` field names/titles, exact
      `int` offsets/subdtype shapes, and per-`id(dtype)` subtree-height memoization with
      keepalive; copied via unbound `np.ndarray.dtype.__get__` / `np.ndarray.copy` while
      preserving shared leaf identity). Object-containing arrays, custom scalar subclasses (such
      as `np.void` subclasses with custom metaclasses), and structured dtypes with non-exact-`str`
      field titles are retained by reference.
    - Exact `list`, `tuple`, `collections.deque` (preserving `maxlen`), and safe `namedtuple`
      types (`type(cls) is type`, MRO `(cls, tuple, object)`, `__slots__ == ()`, exact `str`
      `cls_dict` keys and `_fields`, standard `collections` `_make`, and no overridden core
      `tuple` dunder methods or `__del__`, rebuilt via `tuple.__new__` and indexed via
      `tuple.__len__` / `tuple.__getitem__`). All four sequence types are memoized in `memo` +
      `keepalive` so shared DAGs copy linearly (`list`/`deque` pre-register empty clones to
      support both DAGs and self-referential cycles; `tuple`/safe `namedtuple`/mappings
      re-check `memo` after recursion so mixed-cycle reference topology is entry-point
      independent).
    - Exact `dict`, `collections.OrderedDict` (preserving key order), and
      `collections.defaultdict` (only when `default_factory` is `None` or an allowlisted
      built-in type), pre-validated via C `dict.__iter__` and subtree-height-cached
      `_is_safe_mapping_key` (with empty containers assigned height `0` for order-independent
      depth checks) to ensure every mapping key consists solely of exact built-in/tensor leaf
      types or exact/safe `namedtuple` containers thereof. Validated mappings preserve original
      mapping key identity (keeping tensor and tuple-of-tensor key lookups consistent when
      reusing the same key objects in-process across reruns) while recursively snapshotting and
      isolating mapping values. Mappings with unsafe keys or custom factories are retained by
      reference without invoking user code.
    - Explicitly registered `torch.utils._pytree` extension nodes (in `_pytree.SUPPORTED_NODES`,
      excluding basic container types, matched strictly via `is` pointer identity to avoid
      metaclass hooks and hash-collision `__eq__`).
    - Objects statically exposing a `_rerun_snapshot` protocol hook (resolved via C MRO/dict
      inspection without invoking `__getattr__`, `__getattribute__`, `__class__`, or
      `@property __dict__`, distinguishing class descriptors from instance-dict functions).

    Trust boundary: Explicitly registered `torch.utils._pytree` extension nodes
    (`flatten`/`unflatten`) and explicitly defined `_rerun_snapshot` hooks (including custom
    descriptors) form the trusted explicit-extension trust boundary (for example, a registered
    `unflatten` function receives cloned leaf tensors and may process them according to its own
    logic). Only standard runtime lookup/binding exceptions (`AttributeError`, `KeyError`,
    `NotImplementedError`, `TypeError`, `ValueError`, `RuntimeError`, `RecursionError`) are
    caught for safe fallback; other exceptions raised by a hook (such as `IndexError` or
    `OSError`) propagate unchanged to expose defects.

    Objects outside this allowlist (including unregistered custom `dict` subclasses, custom
    `__dict__` objects, and custom keys/factories) are retained by reference without executing
    user code. To isolate custom types, register them with `torch.utils._pytree` or implement
    `_rerun_snapshot(self)`. Cyclic mappings are not pre-registered and remain bounded by
    Python's recursion limit (`RecursionError`).
    """
    memo: dict[int, Any] = {}
    keepalive: list[Any] = []
    return _snapshot_value(result, memo, keepalive)


def _read_tensor_scalar(tensor: torch.Tensor) -> float:
    """Read scalar float using unbound `torch.Tensor.item` for exact Tensor/Parameter."""
    if _type_in_exact(_exact_type(tensor), _EXACT_TENSOR_TYPES):
        return float(torch.Tensor.item(tensor))
    return float(tensor.item())


def _compare_floats(a: torch.Tensor, b: torch.Tensor) -> float:
    """Internal function that implements the default compare_func.

    Check the validate_result() method of the RerunStateMachine class for details.
    """
    af: float = _read_tensor_scalar(a)
    bf: float = _read_tensor_scalar(b)
    if math.isnan(af) or math.isnan(bf):
        return COMPARISON_MATCH if (math.isnan(af) and math.isnan(bf)) else COMPARISON_MISMATCH
    if math.isinf(af) or math.isinf(bf):
        return COMPARISON_MATCH if (af == bf) else COMPARISON_MISMATCH
    if af == bf:
        return COMPARISON_MATCH
    if math.isinf(af - bf) or math.isinf(af + bf):
        af *= 0.5
        bf *= 0.5
    denom: float = af + bf
    if denom == 0.0:
        return COMPARISON_MISMATCH
    return math.fabs((af - bf) / denom * 2)
