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

Save the following as `offline_qad_recipe.py` at the repo root. Adjust the sequence
width, batch size, learning rate, and checkpoint interval for your workload. The
teacher uses one unweighted source, disables training-time dropout, and scores the
whole source once. The student builds its schedule from the corpus and uses the
stored labels and loss masks during training.

```python
import os
from pathlib import Path

from megatron.bridge.conversion.checkpoint import load_model_config
from megatron.core.optimizer import OptimizerConfig
from megatron.training.config import (
    CheckpointConfig,
    DataConfig,
    DataloaderConfig,
    LoggerConfig,
    LogitsLoadConfig,
    LogitsSaveConfig,
    OfflineDistillationConfig,
    PretrainConfigContainer,
    SchedulerConfig,
    TokenizerConfig,
    TrainingConfig,
    ValidationConfig,
)
from megatron.training.datasets.sft_dataset import SFTDatasetConfig
from megatron.training.vocab_utils import model_vocab_size


def _recipe(*, dump: bool) -> PretrainConfigContainer:
    root = Path(os.environ["QAD_ROOT"])
    initial_checkpoint = os.environ["TEACHER_CKPT" if dump else "PTQ_CKPT"]
    model, _ = load_model_config(initial_checkpoint)
    width = 1024
    model.transformer.max_seq_length_per_sample = width
    model.transformer.calculate_per_token_loss = True
    model.transformer.hidden_dropout = 0.0
    model.transformer.attention_dropout = 0.0

    checkpoint_dir = str(root / ("teacher-progress" if dump else "student"))
    if dump:
        dataset = SFTDatasetConfig(
            random_seed=1234,
            sequence_length=width,
            blend=([os.environ["SFT_DATA"]], None),
            split="100,0,0",
            path_to_cache=str(root / "data-cache"),
            reset_position_ids=False,
            reset_attention_mask=False,
            eod_mask_loss=False,
            create_attention_mask=False,
        )
        kd = OfflineDistillationConfig(
            teacher_save=LogitsSaveConfig(
                directory=str(root / "corpus"), corpus_source="sft", top_k=16
            )
        )
    else:
        dataset = None
        kd = OfflineDistillationConfig(
            student_load=LogitsLoadConfig(
                corpus_blend=str(root / "blend.json"), loss_alpha=1.0
            )
        )

    return PretrainConfigContainer(
        model=model,
        mixed_precision="bf16_mixed",
        train=TrainingConfig(
            train_iters=None if dump else 32,
            micro_batch_size=1,
            global_batch_size=8,
            freeze_all_layers=dump,
        ),
        validation=ValidationConfig(eval_iters=0),
        optimizer=OptimizerConfig(
            optimizer="adam",
            lr=5e-6,
            min_lr=5e-6,
            weight_decay=0.0,
            use_distributed_optimizer=not dump,
        ),
        scheduler=SchedulerConfig(lr_decay_style="constant"),
        data=DataConfig(
            dataset=dataset, dataloader=DataloaderConfig(dataloader_type="single")
        ),
        tokenizer=TokenizerConfig(
            tokenizer_type="SFTTokenizer",
            tokenizer_model=os.environ["TOKENIZER"],
            sft_tokenizer_prompt_format="default",
            padded_vocab_size=model_vocab_size(
                model.vocab_size,
                should_pad_vocab=model.should_pad_vocab,
                make_vocab_size_divisible_by=model.make_vocab_size_divisible_by,
                tensor_model_parallel_size=model.transformer.tensor_model_parallel_size,
            ),
        ),
        checkpoint=CheckpointConfig(
            ckpt_format="torch_dist",
            load=initial_checkpoint if dump else checkpoint_dir,
            pretrained_checkpoint=None if dump else initial_checkpoint,
            save=checkpoint_dir,
            save_interval=8,
            save_optim=not dump,
            save_rng=not dump,
            exit_on_missing_checkpoint=True,
            async_save=dump,
            use_persistent_ckpt_worker=dump,
            dist_ckpt_strictness="raise_all",
        ),
        logger=LoggerConfig(log_interval=1),
        offline_distillation=kd,
    )


def teacher() -> PretrainConfigContainer:
    return _recipe(dump=True)


def student() -> PretrainConfigContainer:
    return _recipe(dump=False)
```

For an indexed pretraining source, use the matching `GPTDatasetConfig` and tokenizer
in place of the SFT settings. Use the same token-to-ID mapping in teacher and student
recipes. The student execution width must accommodate the stored rows and fit the
model's positional capacity. When using context parallelism, make the width a
multiple of twice the context-parallel size. Match the global batch to the number
of data-parallel ranks and the microbatch size.

Write the blend configuration to `$QAD_ROOT/blend.json`. Weights are relative sample
shares. To blend multiple named sources, dump each source completely and list each
name with its weight. Choose a lane count that is a multiple of student data
parallelism times the microbatch size.

```bash
cat > "$QAD_ROOT/blend.json" <<EOF_BLEND
{
  "corpus": "$QAD_ROOT/corpus",
  "sources": {"sft": 1.0},
  "seed": 1234,
  "lanes": 8
}
EOF_BLEND
```

## Run the teacher and student

From the repo root inside a GPU allocation, validate both recipes first. Start
student training after the teacher publishes the complete corpus. For separate
Slurm jobs, use an `afterok` dependency and a corpus directory visible to both jobs.

```bash
runner=examples/bridge/recipes/run_recipe.py
python "$runner" --recipe offline_qad_recipe:teacher --dry-run
python "$runner" --recipe offline_qad_recipe:student --dry-run

python -m torch.distributed.run --standalone --nproc-per-node=1 "$runner" \
    --recipe offline_qad_recipe:teacher
python -m torch.distributed.run --standalone --nproc-per-node=1 "$runner" \
    --recipe offline_qad_recipe:student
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
