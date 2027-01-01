# Offline Quantization-Aware Distillation

Offline QAD trains a fake-quantized student against log-probabilities from a
frozen teacher. First score the training data with the teacher. Then initialize the
student from a post-training quantization (PTQ) checkpoint and train against the
saved targets. This workflow uses the native Python recipe runner and supports
text GPT and Hybrid models with compatible Megatron distributed checkpoints.

V3 is the default format. It stores token IDs, labels, masks, and sparse teacher
targets together. A **corpus** stores a complete pass over each source and lets the
student choose a weighted blend and training budget. A **replay cache** captures
the teacher's configured training run and lets the student consume that stream.
The example below uses a corpus with one SFT source. See the
[V3 format guide](offline_logits_distillation_v3.md) for cache sizing, parallelism,
and resume behavior.

## Prepare the teacher and student checkpoints

Use a Megatron training environment with ModelOpt and the dependencies for your
model. If your weights are already in a native Megatron `torch_dist` checkpoint,
set `TEACHER_CKPT` to its root. For a supported Hugging Face model, follow the
[AutoBridge conversion guide](../../../examples/bridge/README.md) to import the
teacher. Keep the teacher checkpoint available for the dump and keep the same
tokenizer assets for PTQ and both KD recipes.

Set the paths below to your checkpoint root, tokenizer directory, training JSONL,
and calibration JSONL. The training file uses one `{"messages": [...]}` record per
row for the SFT dataset. The example PTQ command uses a local file with one
`{"text": "..."}` record per calibration example.

```bash
export QAD_ROOT=/path/to/qad-run
export TEACHER_CKPT=/path/to/bf16-checkpoint
export TOKENIZER=/path/to/tokenizer
export SFT_DATA=/path/to/train.jsonl
export CALIBRATION_DATA=/path/to/calibration.jsonl
export PTQ_CKPT="$QAD_ROOT/ptq"
export MODEL_CONFIG=your-model-config
mkdir -p "$QAD_ROOT/teacher-progress"
```

Run `quantize.sh` from the repo root inside a GPU allocation. Choose a
`MODEL_CONFIG` supported by the script's `conf/` directory, or supply a matching
config as described in the [ModelOpt examples](../../../examples/post_training/modelopt/README.md).
The command below uses NVFP4 fake quantization and leaves the model trainable.
Choose a quantization recipe supported by your model and hardware.

```bash
TP=1 PP=1 CP=1 EP=1 ETP=1 DP=1 \
HF_MODEL_CKPT="$TOKENIZER" MLM_MODEL_CKPT="$TEACHER_CKPT" MLM_MODEL_SAVE="$PTQ_CKPT" \
MLM_EXTRA_ARGS="--export-default-te-spec --calib-dataset-path-or-name $CALIBRATION_DATA --calib-size 128 --calib-max-sequence-length 1024 --skip-generate" \
bash examples/post_training/modelopt/quantize.sh "$MODEL_CONFIG" NVFP4_DEFAULT_CFG
```

ModelOpt tools build the model from the configuration saved with an MLM checkpoint,
so the architecture comes from the checkpoint; the launch sets the parallel sizes,
sequence length, and initialization. Checkpoints without a saved configuration are
built from the command line. `--export-default-te-spec` selects the Transformer Engine
spec. The student recipe reads the resulting model config and restores its saved
ModelOpt state during setup.

## Define the corpus recipes

Start with two native recipe factories for your workload. In the template below,
replace the `my_training_recipes` import with factories that each return a fresh
`PretrainConfigContainer`. The teacher factory should use the BF16 checkpoint's
model config and a configured dataset. The student factory should use the PTQ
checkpoint's model config, including its ModelOpt transformations. Keep the
optimizer, scheduler, logging, batch sizes, precision, and parallelism in those
base recipes. Use the same tokenizer and token-to-ID mapping for both phases.

Save the adapted template as `offline_qad_recipe.py` at the repo root. It shows
the changes needed to dump one source and train on the resulting corpus.

```python
import os
from pathlib import Path

from megatron.training.config import LogitsLoadConfig, LogitsSaveConfig, OfflineDistillationConfig

# Placeholder module and factory names. Replace with your native recipes.
from my_training_recipes import student_base, teacher_base


def teacher():
    cfg = teacher_base()
    root = Path(os.environ["QAD_ROOT"])
    cfg.train.freeze_all_layers = True
    cfg.train.train_samples = None  # Corpus mode sets its budget to one source pass.
    cfg.validation.eval_iters = 0
    cfg.model.transformer.attention_dropout = 0.0
    cfg.model.transformer.hidden_dropout = 0.0
    cfg.data.dataloader.dataloader_type = "single"
    cfg.data.dataset.blend = ([os.environ["SFT_DATA"]], None)
    cfg.data.dataset.blend_per_split = None

    cfg.checkpoint.load = os.environ["TEACHER_CKPT"]
    cfg.checkpoint.pretrained_checkpoint = None
    cfg.checkpoint.save = str(root / "teacher-progress")
    cfg.checkpoint.async_save = True  # Logits upload in the async checkpoint worker.
    cfg.checkpoint.use_persistent_ckpt_worker = True
    cfg.offline_distillation = OfflineDistillationConfig(
        teacher_save=LogitsSaveConfig(
            directory=str(root / "corpus"), corpus_source="sft", top_k=16
        )
    )
    return cfg


def student():
    cfg = student_base()
    root = Path(os.environ["QAD_ROOT"])
    cfg.data.dataset = None  # The corpus supplies training tokens, labels, and masks.
    cfg.data.dataloader.dataloader_type = "single"

    cfg.checkpoint.pretrained_checkpoint = os.environ["PTQ_CKPT"]
    cfg.checkpoint.save = str(root / "student")
    cfg.checkpoint.load = cfg.checkpoint.save
    cfg.offline_distillation = OfflineDistillationConfig(
        student_load=LogitsLoadConfig(corpus_blend=str(root / "blend.json"), loss_alpha=1.0)
    )
    return cfg
```

The teacher base recipe needs a fixed global batch size and a positive
`checkpoint.save_interval`, which also controls how often logits are published.
Corpus mode scores one unweighted source in order. For an indexed source, use a
`GPTDatasetConfig` and point the blend at the indexed dataset prefix. For a frozen
MoE teacher, disable router jitter and token dropping as well. See the
[V3 guide](offline_logits_distillation_v3.md) for execution constraints.

In the student base recipe, choose a training budget (`train_iters` or
`train_samples`) and set `model.transformer.max_seq_length_per_sample` to a width
that fits the cached rows and the model's positional capacity. With context
parallelism, use a multiple of twice the context-parallel size. The student uses
its own global batch size and checkpoint cadence. Set `loss_alpha` to the desired
weight of the KD loss. The example uses KD for the entire loss.

Write the blend configuration to `$QAD_ROOT/blend.json`. Weights are relative sample
shares. To blend multiple named sources, dump each source completely and list each
name with its weight. Set `CORPUS_LANES` to a multiple of student data parallelism
times the microbatch size.

```bash
cat > "$QAD_ROOT/blend.json" <<EOF_BLEND
{
  "corpus": "$QAD_ROOT/corpus",
  "sources": {"sft": 1.0},
  "seed": 1234,
  "lanes": ${CORPUS_LANES:?Set the lane count for the student recipe}
}
EOF_BLEND
```

## Run the teacher and student

From the repo root inside a GPU allocation, validate both recipes first. Start
student training after the teacher publishes the complete corpus. For separate
Slurm jobs, use an `afterok` dependency and a corpus directory visible to both jobs.
The launch commands below are for one node. Set `TEACHER_GPUS_PER_NODE` and
`STUDENT_GPUS_PER_NODE` to match each allocation and recipe.

```bash
runner=examples/bridge/recipes/run_recipe.py
python "$runner" --recipe offline_qad_recipe:teacher --dry-run
python "$runner" --recipe offline_qad_recipe:student --dry-run

python -m torch.distributed.run --standalone --nproc-per-node="$TEACHER_GPUS_PER_NODE" \
    "$runner" --recipe offline_qad_recipe:teacher
python -m torch.distributed.run --standalone --nproc-per-node="$STUDENT_GPUS_PER_NODE" \
    "$runner" --recipe offline_qad_recipe:student
```

Check that the dump publishes the expected row count under `corpus/sft/` and the
student reports finite distillation loss and saves a checkpoint. Use a small,
complete source for the first corpus smoke test. The teacher scores its entire
source regardless of the student's training budget. On resume, the teacher uses
its progress tracker and the student resumes from its own checkpoint, with its
corpus plan pinned to the saved manifest.

For **V3 replay** instead, use a fresh run directory and initialize the teacher
with a finite `train_iters` budget. Set `teacher_save=LogitsSaveConfig(directory=cache,
top_k=16)` and `student_load=LogitsLoadConfig(directory=cache, loss_alpha=1.0)`.
The student still takes training inputs directly from the V3 cache. See the
[V3 replay launch and resume instructions](offline_logits_distillation_v3.md#loading).
