# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from dataclasses import dataclass

import torch
from torch.distributed.checkpoint.stateful import Stateful


@dataclass
class TrainState(Stateful):
    """Dataclass to hold the mutable and checkpointable state of the training process.

    Inherits from Stateful for distributed checkpointing compatibility.
    Tracks iteration count, consumed samples, flags for train/valid/test phases,
    and floating-point operations.
    """

    iteration: int = 0  # tracks iters as train progresses, whereas args.iteration only updated on resume
    resume_iteration: int = 0  # during training might need to know which iter was resumed, but this does not need to be ckpt'd
    consumed_train_samples: int = 0
    skipped_train_samples: int = 0
    consumed_valid_samples: int = 0
    # NaN records that some training steps have no FLOP estimate. Preserve it on
    # resume rather than presenting a partial total as the full run's compute.
    num_floating_point_operations_so_far: float = 0.0
    # FLOPs at the start of this run; derived on resume, not checkpointed.
    resume_num_floating_point_operations: float = 0.0
    do_train: bool = False
    do_valid: bool = False
    do_test: bool = False
    release: bool = False
    # Whether this run's primary checkpoint load applied finetune semantics (a fresh iteration
    # and schedule): --finetune, the pretrained-checkpoint fallback or --freeze-all-layers.
    # Written by load_checkpoint(record_finetune=True); not checkpointed.
    effective_finetune: bool = False
    # Pin the input schedule when a V3 student resumes. Storage directories remain
    # configuration, so an equivalent replacement dump can be used after corruption.
    offline_kd_replay_end: int | None = None
    offline_kd_corpus_manifest_hash: str | None = None
    # Corpus teacher epoch discovery is repeated at startup, not restored from a checkpoint.
    offline_kd_corpus_samples: int = 0

    def state_dict(self) -> dict[str, torch.Tensor]:
        """Serializes the training state into a dictionary of tensors.

        Conforms to the Stateful interface for distributed checkpointing.

        Returns:
            A dictionary where keys are state variable names and values are
            their corresponding tensor representations.
        """
        return {
            # TrainState comes from Megatron-Bridge, however that repo used 'step' instead of 'iteration'
            # for both the state dict and the dataclass attribute. 'iteration' is more consistent with
            # Megatron-LM, but using 'step' for the state dict will allow pre-unification Bridge checkpoints
            # to work without issue when loading in Megatron-LM after unification.
            # The same applies for 'floating_point_operations_so_far' (Megatron-Bridge) vs
            # 'num_floating_point_operations_so_far' (Megatron-LM).
            "step": torch.tensor(self.iteration, dtype=torch.int64),
            "consumed_train_samples": torch.tensor(self.consumed_train_samples, dtype=torch.int64),
            "skipped_train_samples": torch.tensor(self.skipped_train_samples, dtype=torch.int64),
            "consumed_valid_samples": torch.tensor(self.consumed_valid_samples, dtype=torch.int64),
            # float64 because the accumulated FLOP count can exceed the int64 max (2**63 - 1).
            "floating_point_operations_so_far": torch.tensor(
                self.num_floating_point_operations_so_far, dtype=torch.float64
            ),
            "release": torch.tensor(self.release, dtype=torch.bool),
            "offline_kd_replay_end": torch.tensor(
                -1 if self.offline_kd_replay_end is None else self.offline_kd_replay_end,
                dtype=torch.int64,
            ),
            "offline_kd_corpus_manifest_hash": torch.tensor(
                list((self.offline_kd_corpus_manifest_hash or "").encode("utf-8")),
                dtype=torch.uint8,
            ),
        }

    def load_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Load the training state from a state dictionary.

        Args:
            state_dict: A dictionary containing the state variables as tensors.
        """
        self.iteration = state_dict["step"].item()
        self.consumed_train_samples = state_dict["consumed_train_samples"].item()
        self.skipped_train_samples = state_dict["skipped_train_samples"].item()
        self.consumed_valid_samples = state_dict["consumed_valid_samples"].item()
        self.num_floating_point_operations_so_far = float(
            state_dict["floating_point_operations_so_far"].item()
        )
        self.release = state_dict.get("release", torch.tensor(False, dtype=torch.bool)).item()
        replay_end = state_dict.get("offline_kd_replay_end")
        self.offline_kd_replay_end = (
            None if replay_end is None or replay_end.item() < 0 else int(replay_end.item())
        )
        manifest_hash = state_dict.get("offline_kd_corpus_manifest_hash")
        self.offline_kd_corpus_manifest_hash = (
            bytes(manifest_hash.tolist()).decode("utf-8")
            if manifest_hash is not None and manifest_hash.numel()
            else None
        )
