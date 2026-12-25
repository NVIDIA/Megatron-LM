{/*
   Copyright (c) 2022-2026, NVIDIA CORPORATION. All rights reserved.
   NVIDIA CORPORATION and its licensors retain all intellectual property
   and proprietary rights in and to this software, related documentation
   and any modifications thereto. Any use, reproduction, disclosure or
   distribution of this software and related documentation without an express
   license agreement from NVIDIA CORPORATION is strictly prohibited.
*/}

# dist_checkpointing package

A library for saving and loading the distributed checkpoints.
A *distributed checkpoint* in Megatron Core uses the ``torch_dist`` format,
a custom checkpointing mechanism built on top of PyTorch's native
checkpointing capabilities.

A key property of distributed checkpoints is that a checkpoint saved under one
parallel configuration (tensor, pipeline, or data parallelism) can be loaded
under a different parallel configuration. This enables flexible scaling and
resharding of models across heterogeneous training setups.

Using the library requires defining sharded state_dict dictionaries with functions from  *mapping* and *optimizer* modules.
Those state dicts can be saved or loaded with a *serialization* module using strategies from *strategies* module.

## Safe Checkpoint Loading

Since **PyTorch 2.6**, the default behavior of `torch.load` is `weights_only=True`.
This ensures that only tensors and allow-listed classes are loaded, reducing the risk of arbitrary code execution.

If you encounter an error such as:

```bash
WeightsUnpickler error: Unsupported global: GLOBAL argparse.Namespace was not an allowed global by default.
```

you can fix it by explicitly allow-listing the missing class in your script:

```python
import torch, argparse

torch.serialization.add_safe_globals([argparse.Namespace])
```

## Checkpointing Distributed Optimizer

### Checkpoint Compatibility and Optimizer State Formats

Beginning with **mcore v0.14**, the ``flattened_range`` attribute was removed from ``dist_checkpointing``. As a result:

- Optimizer states saved with mcore versions &lt;= 0.14 can no longer be loaded directly. Loading these legacy optimizer states is not supported because the required sharded metadata is no longer available. If you need to continue training from older checkpoints, refer to the workaround described below.
- Model weights from older checkpoints remain fully compatible. No extra steps are needed—model weights from checkpoints created by earlier versions load automatically; simply add the ``--no-load-optim`` flag.

### Workaround: Loading legacy optimizer states with ToT MCore

**Step 1: Convert the legacy checkpoint using mcore v0.15.0**

Run a dummy training job with mcore v0.15.0 to re-save the checkpoint with new optimizer states format.

```bash
MODEL_TRAIN_PARAMS=(
    # Define model architecture and training parameters here
)
OLD_CKPT=/workspace/mcore_ckpt_old
CONVERTED_CKPT=/workspace/mcore_ckpt_0.15.0

torchrun --nproc_per_node=8 /opt/megatron-lm/pretrain_gpt.py \
   --save-interval 1 \
   --eval-interval 1 \
   --exit-interval 1 \
   --eval-iters 1 \
   --use-distributed-optimizer \
   --save ${CONVERTED_CKPT} \
   --load ${OLD_CKPT} \
   --ckpt-format torch_dist \
   "${MODEL_TRAIN_PARAMS[@]}"
```

**Step 2: Load the converted checkpoint with ToT MCore**

Use the converted checkpoint as the input for continued training with ToT MCore.

```bash
MODEL_TRAIN_PARAMS=(
    # Define model architecture and training parameters here
)
NEW_CKPT=/workspace/mcore_ckpt_new
CONVERTED_CKPT=/workspace/mcore_ckpt_0.15.0

torchrun --nproc_per_node=8 /opt/megatron-lm/pretrain_gpt.py \
   --use-distributed-optimizer \
   --save ${NEW_CKPT} \
   --load ${CONVERTED_CKPT} \
   --ckpt-format torch_dist \
   "${MODEL_TRAIN_PARAMS[@]}"
```

After this step, training can proceed normally using ToT MCore with fully supported optimizer state loading.

## Distributed Optimizer Checkpoint Formats

The refactor of the Distributed Optimizer introduces **two checkpoint formats**:

- dp_reshardable (Default)
   - Fast save/load performance.
   - Not reshardable — not possible to change model parallelism when using this format.
   - Recommended for general training when model parallelism changes are not needed.
- fully_reshardable
   - Fully reshardable — supports arbitrary changes in model parallelism.
   - Slower than dp_reshardable.
   - Enabled via the ``--dist-ckpt-optim-fully-reshardable`` flag.

### Workflow for Changing Model Parallelism

You can combine formats to optimize both flexibility and performance:

   1. Train using ``dp_reshardable`` (default) for faster checkpointing.
   2. When you need to change model parallelism:

      - Stop training.
      - Change model parallelism for train config.
      - Resume training with ``--dist-ckpt-optim-fully-reshardable``.

   3. Save at least one checkpoint under the new model parallel configuration.
   4. (Optional) To continue the training with updated model parallelism and better checkpointing performance, stop training and switch back to ``dp_reshardable`` format by removing ``--dist-ckpt-optim-fully-reshardable``.

### Master Weights of the Precision-Aware Optimizer

With bf16 and `--use-precision-aware-optimizer`, Transformer Engine's `FusedAdam` keeps the fp32 master weight of each bf16 parameter as the parameter itself and its low 16 bits as int16 remainders (`OptimizerConfig.store_param_remainders`, on by default). What a checkpoint holds for these master weights depends on its format:

- `fully_reshardable`, `dp_zero_gather_scatter` and the distributed optimizer file of the `torch` checkpoint format hold fp32 master weights. They load with `store_param_remainders` on or off, and into an optimizer that is not precision-aware.
- `dp_reshardable` and `fully_sharded_model_space` hold each master copy in the dtype the optimizer keeps it in, and record which. A checkpoint saved with `store_param_remainders` loads into a run with it, and into any run that keeps fp32 master copies, which joins the remainders with the parameters into the master weights: a run with `store_param_remainders` off, or an optimizer that is not precision-aware. A precision-aware run with another `main_params_dtype` rejects it, because the int16 remainders are not exact in its master copies. A checkpoint saved without `store_param_remainders`, by an optimizer that is precision-aware or not, is rejected by a bf16 precision-aware run with it, because its master weights would be truncated to int16. Both rejections come before the load changes any state; load such a checkpoint in a setting that accepts it, or without its optimizer state.

Checkpoints saved by earlier versions do not record this. In the formats that hold fp32 master weights, those saved with `store_param_remainders` hold the int16 remainders cast to fp32 in place of the master weights; a `dp_reshardable` or `fully_sharded_model_space` one holds the remainders themselves, which torch DCP casts to fp32 for a run that keeps fp32 master copies without `store_param_remainders`. A rank recognizes remainders cast to fp32 among the master weights it loads together, which are then all integers in the int16 range, some of them not a rounding of their loaded parameters; it joins them with the parameters into the master weights, which an optimizer with master copies of another dtype casts to them, and logs a warning. Torch DCP casts the remainders of a `dp_reshardable` or `fully_sharded_model_space` checkpoint straight to master copies of another dtype, where they cannot be told apart, so load such a checkpoint into a run that keeps fp32 master copies. One saved by an earlier version without `store_param_remainders` still loads its master weights truncated to int16 into a run with it, which can only warn that it cannot tell, so load such a checkpoint with `store_param_remainders` off.

## Async Checkpoint Saving Strategy

The framework supports asynchronous checkpoint saving to improve training performance by offloading I/O operations. 

To use the async strategy, you must install the `nvidia-resiliency-ext` package.

```bash
git clone https://github.com/NVIDIA/nvidia-resiliency-ext
cd nvidia-resiliency-ext
pip install .
```

> NOTE

- If `nvidia-resiliency-ext` is not installed, the async strategy will not be available.

### Async Saving for `fsdp_dtensor` and `torch_dcp` checkpoints

Starting from mcore v0.17, asynchronous checkpoint saving is supported for `fsdp_dtensor` and `torch_dcp` formats.

Note that async saving for these formats requires the `nvidia-resiliency-ext` package.

## Subpackages

- [dist_checkpointing.strategies package](dist_checkpointing.strategies.md)

