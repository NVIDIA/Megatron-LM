# Amazon Ergo at 128K on GB300

The pretraining and packed SFT recipes use 128 GB300s with TP=PP=ETP=1,
CP=EP=32 and four data-parallel replicas. Each step processes four 131,072-token
samples or packs, one per replica. Megatron FSDP v2 shards parameters, gradients
and optimizer state. The recipes disable prefetch and recompute one complete
Ergo block at a time to limit peak memory.

Both recipes start with random weights and mock data. They run 25 steps
without downloading a model or writing checkpoints. These are throughput
presets. Adjust the learning rate, schedule and training duration for your data.

## Inspect the configurations

Run from the repository root in a Megatron-LM training environment.

```bash
module=megatron.bridge.models.ergo.recipes.gb300.ergo
uv run python examples/bridge/recipes/run_recipe.py --dry-run --recipe "$module:ergo_128k_pretrain_config"
uv run python examples/bridge/recipes/run_recipe.py --dry-run --recipe "$module:ergo_128k_sft_config"
```

## Run on 32 nodes with four GPUs each

Use a shared checkout and the same environment on every node. In a Slurm
allocation, select one factory and launch one torchrun agent per node.

```bash
export RECIPE=megatron.bridge.models.ergo.recipes.gb300.ergo:ergo_128k_pretrain_config
# For packed SFT, use ergo_128k_sft_config in the same module.
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
export CUDA_DEVICE_MAX_CONNECTIONS=32 CUDA_MODULE_LOADING=EAGER
export NCCL_NVLS_ENABLE=0 TORCH_COMPILE_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

srun --nodes=32 --ntasks=32 --ntasks-per-node=1 --gpus-per-node=4 --kill-on-bad-exit=1 \
  bash -c 'uv run --no-sync python -m torch.distributed.run \
    --nnodes=32 --nproc-per-node=4 --node-rank="$SLURM_NODEID" \
    --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
    examples/bridge/recipes/run_recipe.py --recipe "$RECIPE" "$@"' bash
```

For a sustained throughput measurement, skip the first five iterations and
divide the total model FLOPs for steps 6–25 by their elapsed seconds, 128 GPUs
and `1e12`. SFT throughput depends on the lengths of the packed conversations.

## Train on your data

Append overrides to the `srun` command after the final `bash`. For pretraining,
provide the prefix of an indexed GPT dataset and its matching Ergo tokenizer.

```bash
'data.dataset.blend=[["/data/train_text_document"],null]' \
tokenizer.tokenizer_type=HuggingFaceTokenizer tokenizer.tokenizer_model=/data/ergo-tokenizer
```

For SFT, select `ergo_128k_sft_config` and provide JSONL with a `messages`
array of role/content pairs per row. Each row is one pack, padded or truncated
to 131,072 tokens. Use one conversation per row or separate conversations
within a row with system messages. The default prompt format uses the
tokenizer's chat template and includes prompts in the loss.

```bash
'data.dataset.blend=[["/data/train.jsonl"],null]' \
tokenizer.tokenizer_type=SFTTokenizer tokenizer.tokenizer_model=/data/ergo-tokenizer \
checkpoint.pretrained_checkpoint=/checkpoints/ergo-pretrain logger.log_throughput=false
```

Use a Megatron `fsdp_dtensor` checkpoint root for `checkpoint.pretrained_checkpoint`.
This loads weights and starts a fresh optimizer. To save or resume training
state, set `checkpoint.save=/checkpoints/run checkpoint.save_interval=10`
or `checkpoint.load=/checkpoints/run`, respectively.

## Check a replay

The throughput presets allow nondeterministic kernels. For a reproducibility
check, use `model.transformer.deterministic_mode=true` on **both** runs, keep
the same GPU allocation, and keep the original training schedule. For example,
run two steps with `train.train_iters=2 checkpoint.save=/checkpoints/control
checkpoint.save_interval=1`. Then replay the second step with
`train.train_iters=2 checkpoint.load=/checkpoints/control checkpoint.ckpt_step=1`.
Use a separate save directory for the replay if you want to compare the
resulting checkpoints.
