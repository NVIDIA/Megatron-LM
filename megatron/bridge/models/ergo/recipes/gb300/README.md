# Amazon Ergo at 128K on GB300

Both recipes use THD attention on 128 GB300s with TP=PP=ETP=1, CP=8,
EP=32 and 16 data-parallel replicas. The global batch has 16 samples or packs
of 131,072 tokens each. Ulysses all-to-all distributes Ergo's eight KV heads
across the eight context-parallel ranks. Megatron FSDP v2 shards parameters,
gradients and optimizer state. The recipes disable prefetch and recompute
two Ergo blocks (four Hybrid layers) at a time.

Pretraining uses inter-document masking to keep attention within each GPT
document. CP pads each document to a multiple of 16 tokens, so ranks can
receive different numbers of tokens. The `dp_balanced` packing scheduler
gives NCCL EP a common limit of 16,640 tokens per rank, including 256 slots
of padding headroom. The SFT dataset supplies aligned conversation boundaries
in each pack. Both paths pass cumulative sequence lengths to Transformer Engine.

Use Transformers 5.25.0 or later for the native `ErgoConfig`. Use a
Transformer Engine build with NCCL EP, GroupedTensor GEMMs, the grouped
MLP op fuser with `ScaledSReLU`, fused routing and fused cross-entropy. The op
fuser uses unit scales because Ergo applies routing weights after the expert
output normalization. That final operation uses a Triton kernel.
The kernel normalizes in FP32, rounds to BF16, applies the routing weight in
FP32 and sends BF16 outputs to NCCL EP for combination. FSDP communicates
gradients in BF16 and stores the main gradients in FP32. These rounding steps
can change training results relative to the FP32 all-to-all path.

Both recipes start with random weights and use mock data by default.
Megatron FSDP v2 initializes one sharding unit at a time on the GPU. This
uses the CUDA RNG streams for expert initialization, so a CPU-initialized
run with the same seed can start with different weights. The recipes run
25 steps without downloading a model or writing checkpoints. Adjust the
learning rate, schedule and training duration for your data.

## Inspect the configurations

Run from the repository root in a Megatron-LM training environment.

```bash
module=megatron.bridge.models.ergo.recipes.gb300.ergo
uv run python examples/bridge/recipes/run_recipe.py --dry-run --recipe "$module:ergo_128k_pretrain_config"
uv run python examples/bridge/recipes/run_recipe.py --dry-run --recipe "$module:ergo_128k_sft_config"
```

## Run on 32 nodes with four GPUs each

Use a shared checkout and the same environment on every node. In a Slurm
allocation, define this function to launch one torchrun agent per node.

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

run_ergo() {
  srun --nodes=32 --ntasks=32 --ntasks-per-node=1 --gpus-per-node=4 --kill-on-bad-exit=1 \
    bash -c 'uv run --no-sync python -m torch.distributed.run \
    --nnodes=32 --nproc-per-node=4 --node-rank="$SLURM_NODEID" \
    --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
    examples/bridge/recipes/run_recipe.py --recipe "$RECIPE" "$@"' bash "$@"
}
```

For a three-step smoke test with learned routing, use the
[CP=16 configuration](#choose-a-context-parallel-size). This halves the
token count per GPU and leaves more room for uneven expert loads.

```bash
opts=(model.transformer.context_parallel_size=16 model.transformer.cp_comm_type=all_gather
      train.global_batch_size=8 train.train_iters=3 data.dataloader.num_workers=0)
if [[ $RECIPE == *pretrain_config ]]; then
  opts+=(model.transformer.max_seqlen_per_dp_cp_rank=8448)
fi
run_ergo "${opts[@]}"
```

## Reproduce the model card benchmarks

The [model card](../../card.yaml) reports two synthetic workloads. Both use
random weights. The card's benchmark commands replace learned router logits
with random values to distribute tokens evenly across experts. The recipes
keep learned routing enabled by default.

For pretraining, generate one 131,072-token document per sample. Run this once
from the shared checkout. The extra document supplies the final next-token label.

```bash
mkdir -p work
uv run --no-sync python - <<'PY'
import numpy as np
from megatron.core.datasets.indexed_dataset import IndexedDatasetBuilder

rng = np.random.default_rng(4109)
data = IndexedDatasetBuilder("work/ergo-128k.bin")
for _ in range(401):
    data.add_document(rng.integers(3, 262143, 131072, dtype=np.int32), [131072])
data.finalize("work/ergo-128k.idx")
PY
```

Call `run_ergo` with the overrides following the recipe name in the card's
`pretrain` or `sft_long_context` command. The indexed pretraining benchmark
skips the packing scheduler because the documents are already aligned.
Keep the scheduler for mixed-length documents so that every rank allocates
the same NCCL EP capacity. For SFT, select `ergo_128k_sft_config` and use the
built-in mock SFT dataset. To log to W&B, set `WANDB_API_KEY` in the environment
and append `logger.wandb_project=ergo logger.wandb_exp_name=ergo-128k`.

Skip the first five iterations. Divide the total model FLOPs for steps 6–25
by their elapsed seconds, 128 GPUs and `1e12`. The card also reports means
over steps 16–25. Each step covers 2,097,152 token slots, or 16,384 per GPU.
Mock SFT masks padding in the loss and includes it in token-slot throughput.
Shorter documents change the attention workload, even at the same pack size.

## Choose a context parallel size

CP=8 is the largest Ulysses group supported by Ergo's eight KV heads.
Larger groups require all-gather because ring attention is unavailable for
the sliding-window layers in this setup.

With random weights, learned routing can concentrate enough tokens on a few
expert ranks to exhaust memory. At CP=8 with FP32 Adam moments, pretraining
and SFT both ran out of memory on step 2. Both completed three mock-data
steps with learned routing using the CP=16 command above.

For a global batch of four, use CP=32 instead. Pass these overrides to
`run_ergo`.

```bash
model.transformer.context_parallel_size=32 model.transformer.cp_comm_type=all_gather \
model.transformer.recompute_num_layers=2 train.global_batch_size=4
```

For CP=32 pretraining, also set
`model.transformer.max_seqlen_per_dp_cp_rank=4352` to resize the packing
budget for 4,096 tokens per GPU plus padding.

## Train on your data

Pass the following overrides to `run_ergo`. For pretraining, provide the
prefix of an indexed GPT dataset and its matching Ergo tokenizer.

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
outputs stay in FP32 through token reduction. For the original CP=32, EP=32
configuration, switch context parallelism to all-gather and reset the unused
flex backend to clear the NCCL EP requirement. Use the CP=32 overrides above
and pass these additional settings to `run_ergo`. Recompute one layer at a
time so unfused routing selects the same experts during recomputation.

```bash
model.transformer.recompute_num_layers=1 \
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
