<div align="center">

# Advanced Usage

[Advanced Configuration](#advanced-configuration) |
[Slurm Examples](#slurm-examples) |
[Checkpoint Resume](#checkpoint-resume) |

</div>

## Advanced Configuration

### Understanding Configuration Variables

For simplicity, we use `shell` scripts and variables as arguments. Each script has at least 1 positional
argument `[model_conf]`. Some scripts may require more such as `[qformat]` is needed for
quantization.

```sh
\
    MLM_MODEL_CKPT=<megatron_core_checkpoint> \
    bash quantize.sh [model_conf] [qformat]
```

> **❗ IMPORTANT:** `model_conf` is used to get the corresponding Megatron-LM `${MODEL_ARGS}`. For example,
> `meta-llama/Llama-3.1-8B-Instruct` or `deepseek-ai/DeepSeek-R1` are both supported.
>
> Provide the Megatron-Core checkpoint through variable `${MLM_MODEL_CKPT}` in commandline or
> in a configuration shell script. More variables (e.g. `${TP}`, `${EP}`, ...) can be provided through
> commandline but we recommend passing all variables in a separate `shell` script.

### Using Configuration Scripts

When `${MLM_MODEL_CKPT}` is not set through the commandline, `./env_setup_template.sh` can be used
to pass all variables instead. If you have your own script, use `${SANDBOX_ENV_SETUP}`.

```sh
\
    SANDBOX_ENV_SETUP=<path_to_your_script> \
    bash quantize.sh [model_conf] [qformat]
```

**For Slurm execution**, you **MUST USE** `${SANDBOX_ENV_SETUP}` (default: `./env_setup_template.sh`).
Other variables are not passed through `sbatch` and `srun` automatically.

### Common Configuration Variables

- `MLM_MODEL_CKPT`: Path to the Megatron-Core checkpoint to load (import Hugging Face checkpoints with Megatron-Bridge, see [README](./README.md#megatron-core-checkpoint-prerequisite))
- `HF_MODEL_CKPT`: Hugging Face model name or path, for the tokenizer and for export
- `TP`: Tensor parallelism degree
- `PP`: Pipeline parallelism degree
- `EP`: Expert parallelism degree (for MoE models)
- `ETP`: Expert tensor parallelism degree (for MoE models)
- `MLM_MODEL_SAVE`: Path to save Megatron-LM checkpoint
- `MLM_EXTRA_ARGS`: Additional Megatron-LM arguments (e.g., for uneven PP)

## Checkpoint Resume

WIP
