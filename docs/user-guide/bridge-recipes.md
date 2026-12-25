# Launch a Bridge recipe on Slurm

Use `examples/bridge/recipes/setup_experiment.py` on a login node with Python 3.12
and NeMo Run. The launcher mounts the live checkout into the container. Keep the
checkout and NeMo Run directory on shared storage until the job finishes.
The container supplies Megatron-LM's training and Bridge dependencies.

## Preview a launch

Run from the checkout root. This example renders a Slurm script without submitting it.

```bash
python examples/bridge/recipes/setup_experiment.py \
  --account "$SLURM_ACCOUNT" --partition "$SLURM_PARTITION" \
  --container-image "$TRAINING_IMAGE" --log-dir "$SHARED_DIR/nemo_run" \
  --model deepseek_v3 --gpu gb300 --num-gpus 256 --dtype FP8-MX \
  --benchmark-mode --dry-run \
  --mount "$HF_CACHE:/hf" --env HF_HOME=/hf \
  train.train_iters=80 scheduler.lr_decay_iters=80
```

Remove `--dry-run` to submit. NeMo Run starts one Slurm task per node.
Each task starts one worker per GPU with `python -m torch.distributed.run`.
The listed platforms default to four GPUs per node. Use `--gpus-per-node` for a
different allocation and `--segment 16` on clusters supporting 16-node NVLink
segments. Use `--time` to change the 30-minute limit.

Worker processes install the recipe environment before importing PyTorch.
Inherited settings take precedence over recipe defaults. Repeat `--env KEY=VALUE`
for explicit overrides. Keep credentials out of CLI arguments and job logs.

## Choose a workload

All entries below use 256 GPUs and a microbatch of one.

| Model | GPU | Dtype | Variant | Sequence | Global batch |
| --- | --- | --- | --- | ---: | ---: |
| `deepseek_v3` | GB200, GB300, VRNVL72 | BF16, FP8-MX, NVFP4 | default | 4,096 | 4,096 |
| `deepseek_v3` | GB200, GB300 | FP8-MX | `--variant large_scale` | 4,096 | 256 |
| `deepseek_v4_pro` | GB300, VRNVL72 | FP8-MX | default | 65,536 | 256 |

Selection is exact. V3 reads the `deepseek-ai/DeepSeek-V3` configuration from
Hugging Face or its cache and uses NCCL EP with one visible GPU per rank.
V4 Pro builds its model locally and requires cuDNN DSA and a MoK build for the
target device. The bundled MoK build targets SM100 and SM103. Use a Rubin-capable
build for VRNVL72.

## Training and benchmark modes

Factories return native `PretrainConfigContainer` objects. The default
`benchmark_mode=False` retains normal routing, the long training schedule,
numerical checks, evaluation and checkpoint paths. The original model recipes
start with no data blend and a NullTokenizer. **Supply both data and a matching
tokenizer for real training.** For example, mount the data, tokenizer and output
directory and append these overrides without `--benchmark-mode`.

```bash
--mount "$SHARED_DIR:/shared" \
'data.dataset.blend=[[/shared/data/train],null]' \
tokenizer.tokenizer_type=HuggingFaceTokenizer tokenizer.tokenizer_model=/shared/tokenizer \
tokenizer.vocab_size=null checkpoint.load=/shared/run/checkpoints \
checkpoint.save=/shared/run/checkpoints logger.tensorboard_dir=/shared/run/tb
```

V3 training takes its vocabulary size from the tokenizer. V4 Pro uses the model
vocabulary and packs GPT documents for contiguous context parallelism. Its ordinary
GPT rows can contain multiple documents, so attention runs eagerly.

With `--benchmark-mode` or `factory(benchmark_mode=True)`, the same workload uses
mock data, a fixed model vocabulary, forced router balance, 50 steps, per-step
throughput logging, and no evaluation, checkpoint I/O or loss/gradient NaN checks.
V4 Pro uses seeded single-document THD packs, the benchmark's RoPE and auxiliary
loss settings, and attention-only Transformer Engine graphs. Use ordinary training
mode for convergence checks.

Trailing dotted overrides are applied last, using M-LM's native OmegaConf parser.
Change related fields together, including the learning-rate schedule when shortening
a run and the pipeline layout when changing parallelism. The login-node dry run
checks the allocation and renders the command. To validate the native configuration
in a training image without starting training, run the worker directly.

```bash
module=megatron.bridge.models.deepseek.deepseek_v4.recipes.gb300.deepseek_v4
python examples/bridge/recipes/run_script.py \
  --recipe "${module}:deepseek_v4_pro_pretrain_256gpu_gb300_fp8mx_config" \
  --benchmark-mode --dry-run
```

## Register another recipe

Put the factory in `<model>/recipes/<device>/<model>.py` and add it to that
model's `recipes/launch.toml`. The factory name follows
`<model>_pretrain_<count>gpu_<device>_<dtype>[_<variant>]_config`. The launcher
merges `env.common` and the factory's environment groups in order. This keeps
model imports off the login node and lets each worker read one manifest.
