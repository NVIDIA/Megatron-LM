# Amazon Ergo 128K SFT on 128 GB300 GPUs

The `ergo_128k_sft_config` recipe uses Bridge's `GPTSFTDataset` and the
`Amazon-FMR/Ergo` tokenizer to pack CoderForge SWE_Rebench conversations
into Parquet before training. Each global batch contains 32 packed THD rows
of up to 131,072 tokens. Each conversation is aligned to 16 tokens for CP8.
The loss covers assistant turns and excludes padding. Each replica processes
two packed rows per step.

The recipe uses TP=PP=ETP=1, CP=8, EP=32 and 16 data-parallel replicas. Ulysses
all-to-all distributes Ergo's eight KV heads across eight context-parallel
ranks. Megatron FSDP v2 shards parameters, gradients and optimizer state.
The recipe disables prefetch and recomputes two Ergo blocks (four Hybrid
layers) at a time.

Use Transformers 5.25.0 or later for the native `ErgoConfig`. Use a
Transformer Engine build with NCCL EP, GroupedTensor GEMMs, the grouped
MLP op fuser with `ScaledSReLU`, fused routing and fused cross-entropy. The op
fuser uses unit scales because Ergo applies routing weights after the expert
output normalization. That final operation uses a Triton kernel.
The kernel normalizes in FP32, rounds to BF16, applies the routing weight in
FP32 and sends BF16 outputs to NCCL EP for combination. FSDP communicates
gradients in BF16 and stores the main gradients in FP32. These rounding steps
can change training results relative to the FP32 all-to-all path.

By default, the recipe initializes random weights and runs 25 steps without
saving checkpoints. Pass `checkpoint.pretrained_checkpoint` to start from an
imported model. To use a local copy of the tokenizer, set
`tokenizer.tokenizer_model=/data/ergo-tokenizer`.

## Inspect the configuration

Run from the repository root in a Megatron-LM training environment.

```bash
module=megatron.bridge.models.ergo.recipes.gb300.ergo
uv run python examples/bridge/recipes/run_recipe.py --dry-run --recipe "$module:ergo_128k_sft_config"
```

## Run on 32 nodes with four GPUs each

Use a shared checkout and the same environment on every node. In a Slurm
allocation, define this function to launch one torchrun agent per node.

```bash
export RECIPE=megatron.bridge.models.ergo.recipes.gb300.ergo:ergo_128k_sft_config
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
export CUDA_DEVICE_MAX_CONNECTIONS=32 CUDA_MODULE_LOADING=EAGER
export TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export TOKENIZERS_PARALLELISM=false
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

## Fine-tune at 128K

Use a fresh Megatron FSDP v2 import. On the first run, eight workers on rank
zero tokenize the conversations and prepare packed Parquet rows. Keep the
dataset cache on shared storage so all ranks can read the rows. Subsequent
runs reuse them. Two data loader workers per rank prefetch batches.

The tokenizer identifies assistant turns in one pass over the rendered
conversation. If message text contains ambiguous turn markers, Bridge
renders prefixes to resolve the boundaries. New Parquet files use smaller
row groups for long sequences to reduce the amount decoded per shuffled
read. To rebuild an older cache in a separate directory, pass a new
`data.dataset.offline_packing_specs.tokenizer_model_name` for the same tokenizer.

The recipe reads the pinned CoderForge
dataset from the Hub by default. To use local Parquet shards under
`/data/coderforge/trajectories/SWE_Rebench-*.parquet`, include the last two
overrides below. Omit the forced balancing override for learned routing.

```bash
run_ergo model.transformer.moe_router_force_load_balancing=true \
  data.dataloader.num_workers=2 train.train_iters=20 \
  checkpoint.pretrained_checkpoint=/checkpoints/ergo-fsdp \
  data.dataset.hf_dataset.path_or_dataset=/data/coderforge \
  data.dataset.hf_dataset.subset=null
```

For direct HF import, create the bridge with `AutoBridge.from_hf_pretrained(path)`.
Use `bridge.get_model(cfg.model, load_weights=True, use_megatron_fsdp=True,
ddp_config=cfg.ddp)` with the validated recipe. With meta initialization, the
builder wraps the model first. Bridge runs the registered mappings and loads
the local shards into MFSDP v2 main and compute weights. For a model already
wrapped in v2, use `bridge.load_hf_weights(model)` in place. The streaming
iterator does not populate these buffers.

Use a Megatron `fsdp_dtensor` checkpoint root for `checkpoint.pretrained_checkpoint`.
This loads weights and starts a fresh optimizer. To save or resume training
state, set `checkpoint.save=/checkpoints/run checkpoint.save_interval=10`
or `checkpoint.load=/checkpoints/run`, respectively.

## Use the FP32 all-to-all path and check a replay

The reference path uses all-to-all for expert dispatch so weighted expert
outputs stay in FP32 through token reduction. Pass these overrides to
`run_ergo` to disable the fused expert path and recompute one layer at a time.

```bash
model.transformer.moe_token_dispatcher_type=alltoall \
model.transformer.recompute_num_layers=1 \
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
