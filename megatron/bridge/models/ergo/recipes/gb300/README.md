# Amazon Ergo at 128K on GB300

The pretraining and packed SFT recipes use 128 GB300s with TP=PP=ETP=1,
CP=16, EP=16 and eight data-parallel replicas. Each step processes eight 131,072-token
samples or packs, one per replica. Megatron FSDP v2 shards parameters, gradients
and optimizer state. The recipes disable prefetch and recompute one complete
Ergo block at a time to limit peak memory.

Use Transformers 5.25.0 or later for the native `ErgoConfig`. Use a
Transformer Engine build with NCCL EP, GroupedTensor GEMMs, the grouped
MLP op fuser with `ScaledSReLU`, fused routing and fused cross-entropy. The op
fuser uses unit scales because Ergo applies routing weights after the expert
output normalization. That final operation uses a Triton kernel.
The kernel normalizes in FP32, rounds to BF16, applies the routing weight in
FP32 and sends BF16 outputs to NCCL EP for combination. FSDP communicates
gradients in BF16 and stores the main gradients in FP32. These rounding steps
can change training results relative to the FP32 all-to-all path.

Both recipes start with random weights and mock data. Megatron FSDP v2
initializes one sharding unit at a time on the GPU. This uses the CUDA RNG
streams for expert initialization, so a CPU-initialized run with the same
seed can start with different weights. The recipes run 25 steps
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
export TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export NVTE_FWD_LAYERNORM_SM_MARGIN=20 NVTE_BWD_LAYERNORM_SM_MARGIN=20
export NVTE_FUSED_ATTN=1 NVTE_FLASH_ATTN=1 NVTE_UNFUSED_ATTN=1
export NCCL_NVLS_ENABLE=0 NCCL_GRAPH_REGISTER=0 NCCL_EP_HT_EM_PULL_PUSH=1
export TORCH_NCCL_AVOID_RECORD_STREAMS=1 TORCH_NCCL_HIGH_PRIORITY=1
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

## Choose a context parallel size

At CP=16 each GPU handles 8,192 token slots per step. Each step processes
1,048,576 slots across the 128 GPUs. If you need a global batch of four or
more memory headroom, append these overrides after the final `bash` above.

```bash
model.transformer.context_parallel_size=32 train.global_batch_size=4
```

Both configurations use all-gather for context parallelism. Ergo has eight
key/value heads, so pure Ulysses all-to-all supports at most CP=8. Ring
attention is unavailable for the sliding-window layers in this setup.
On an eight-block 128K proxy at CP=16 and EP=32, using ring attention only
on the global layers sustained 466.84 model TFLOP/s/GPU. All-gather on every
layer sustained 475.51 under the same conditions.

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

## Use the FP32 all-to-all path and check a replay

The reference path uses all-to-all for expert dispatch so weighted expert
outputs stay in FP32 through token reduction. Context parallelism still uses
all-gather. For the original CP=32, EP=32 configuration, append these overrides
after the final `bash`. Resetting the unused flex backend clears the NCCL EP
requirement.

```bash
model.transformer.context_parallel_size=32 train.global_batch_size=4 \
model.transformer.expert_model_parallel_size=32 \
model.transformer.moe_token_dispatcher_type=alltoall \
model.transformer.moe_flex_dispatcher_backend=deepep \
model.transformer.moe_use_grouped_tensor=false \
model.transformer.use_transformer_engine_op_fuser=false \
model.transformer.use_fused_weighted_squared_relu=false \
model.transformer.moe_router_fusion=false model.transformer.moe_router_aux_loss_fusion=false \
model.transformer.cross_entropy_loss_fusion=false \
ddp.grad_reduce_in_fp32=true ddp.megatron_fsdp_grad_comm_dtype=float32
```

To check a replay on the reference path, use these overrides and
`model.transformer.deterministic_mode=true` on **both** runs. Keep the same
GPU allocation and the original training schedule. For example,
run two steps with `train.train_iters=2 checkpoint.save=/checkpoints/control
checkpoint.save_interval=1`. Then replay the second step with
`train.train_iters=2 checkpoint.load=/checkpoints/control checkpoint.ckpt_step=1`.
Use a separate save directory for the replay if you want to compare the
resulting checkpoints.
