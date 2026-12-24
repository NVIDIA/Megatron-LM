# Recipe launchers

| Script | Runs on | Purpose |
| --- | --- | --- |
| `run_recipe.py` | each rank | Train a recipe exactly as its factory returns it. |
| `run_script.py` | each rank | Run a recipe as a benchmark (default) or a training run, with its launch environment. |
| `setup_experiment.py` | Slurm login node | Submit `run_script.py` with NeMo Run. |

## Benchmark a recipe on Slurm

```bash
python examples/bridge/recipes/setup_experiment.py \
  --account <account> --partition <partition> --container-image <image> \
  --model deepseek_v3 --system gb300 --dtype fp8mx --num-gpus 256
```

The login node needs only `nemo_run`
(`uv run --no-project --with nemo-run==0.10.0 python examples/bridge/recipes/setup_experiment.py ...`).
Set `NEMORUN_HOME` to choose where experiments and logs are written. `--submission-dry-run`
prints the batch script without submitting it.

The launcher owns the Slurm job: whole nodes (`--exclusive`, `--mem=0`), one task per GPU, and
on four-GPU nodes a `--segment` of the largest block that divides the allocation and fits one
18-node NVLink rack (16 nodes for 256 GPUs). It requests no GPU resource; where the cluster
needs one, add `--additional-slurm-params "gres=gpu:4"`. Every other argument goes to
`run_script.py`:

| Argument | Meaning |
| --- | --- |
| `--model --system --dtype --num-gpus [--task] [--variant]` | Name the factory `<model>_<task>_<N>gpu_<system>_<dtype>[_<variant>]_config` under `megatron/bridge/models/**/recipes/<system>/`. |
| `--recipe module:function` | Name a factory directly. The launcher still needs `--num-gpus` and `--system` or `--gpus-per-node`. |
| `--no-benchmark-mode` | Build the recipe for training instead of a 50-step throughput measurement. |
| `--tp --pp --cp --ep --etp --vp --mbs --gbs` | Set one config field each. `--tp` also sets sequence parallelism: on above 1, off otherwise. |
| `KEY=VALUE ...` | Set any other config field, for example `train.train_iters=200`; applied last. |
| `--dry-run` | Validate the config in the job and print it with the launch environment. |

The launcher warns when the recipe name is not in the submitting checkout; the recipe's config,
override keys included, is built and checked in the job.

A training run (`--no-benchmark-mode`) puts checkpoints and TensorBoard logs under
`megatron_experiments/` in the job's working directory, `/opt/Megatron-LM` in the container
(the image's copy is read-only under `--container-runtime enroot`).
Point `checkpoint.save`, `checkpoint.load` and `logger.tensorboard_dir` at shared storage that
`--mount` brings in, and raise `--time` from its 30 minutes. Benchmark mode writes neither, so
profiling one with `profiling.use_pytorch_profiler=true` needs `logger.tensorboard_dir=<dir>`
as well: the traces go beside it.

A recipe's `launch_env` is exported in the job only for variables that are not set already;
rank 0 prints the values in effect. To override one, set it in the submitting shell and pass
its name: `--env NCCL_NVLS_ENABLE`.

The job runs the checkout at `/opt/Megatron-LM` in the image. To run another one, mount it
there: `--mount $PWD:/opt/Megatron-LM`.

## Run without the launcher

`run_script.py` takes the same arguments under `torch.distributed.run`, or under `srun` with
one task per GPU:

```bash
srun --ntasks-per-node=4 python examples/bridge/recipes/run_script.py \
  --model deepseek_v3 --system gb300 --dtype fp8mx --num-gpus 256
```

## Differences from Megatron Bridge's performance launcher

Not carried over: Kubernetes and NVCRE executors, Weights & Biases logging and golden-value
checks, retries, profiler plugins, and choosing another recipe or scaling the batch size when
no recipe matches `--num-gpus`. Also:

- CPU and memory binding with `numactl` is replaced by Megatron-LM's own binding of each rank to
  the CPUs of its GPU's NUMA node (`dist.bind_to_gpu_numa_node`, on by default).
- `sudo nvidia-smi` GPU tuning is not run. Bridge locked the memory clock on VRNVL72 by default;
  pass such commands with `--setup-line`, for example
  `--setup-line "srun --ntasks-per-node=1 bash -c 'sudo nvidia-smi -lmc 4752,4752'"`.
- `TRANSFORMERS_OFFLINE=1`, `TOKENIZERS_PARALLELISM=False` and `HF_HUB_OFFLINE=0` are not set;
  pass them with `--env` if the job needs them.
- `--pp` and `--vp` do not re-derive DeepSeek-V3's pipeline layout. A recipe's layout fixes
  the number of stages (16 for these recipes); for another PP x VPP product, pass
  `model.transformer.pipeline_model_parallel_layout=<layout>` too.
