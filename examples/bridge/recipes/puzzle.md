# Pretrain Nemotron Labs 3 Puzzle 75B-A9B on GB200

The [GB200 recipe](../../../megatron/bridge/models/nemotron/recipes/gb200/puzzle.py)
trains from scratch. Its [local configuration](../../../megatron/bridge/models/nemotron/nemotron_3_puzzle/puzzle_hf_pretrained.py)
follows the [published architecture](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-3-Puzzle-75B-A9B-BF16/blob/7cd7fa01bab578cb4e8bde6ebba5e869afa1752d/config.json).
It requires no model download. The 88 decoder layers include 40 Mamba, 40 MoE
and 8 attention layers. Each MoE block specifies its own expert width and routing
top-k. An attention layer and a MoE layer after `MTPSplit` form one prediction head.

Use the [Bridge environment](../README.md#environment) with Mamba, Transformer
Engine and HybridEP installed. From the repository root, inspect the recipe
without initializing distributed training or allocating model weights.

```bash
uv run --no-sync python examples/bridge/recipes/run_recipe.py --dry-run \
  --recipe megatron.bridge.models.nemotron.recipes.gb200.puzzle:nemotron_3_puzzle_pretrain_16gpu_gb200_bf16_config
```

## Run on four nodes

Place four nodes with four GPUs each in one NVLink domain. The recipe uses
EP16 and TP1/PP1/CP1/ETP1, BF16, full recomputation and precision-aware Adam.
The default run takes 20 steps with sequence length 2048, microbatch size 1 and
global batch size 32. It saves distributed checkpoints every 10 steps.

Set `MASTER_ADDR` to the hostname of node 0 on all four nodes and assign a
different `NODE_RANK` from 0 to 3 to each node. For GB200 NVL72, set
`NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=16`, `NUM_OF_TOKENS_PER_CHUNK_COMBINE_API=128`,
`NVLINK_DOMAIN_SIZE=72` and `USE_MNNVL=1` in the worker environment.

Run the following command once per node. Replace the shared paths with a
Megatron indexed dataset prefix (omit `.bin` and `.idx`), the matching GPT-2
vocabulary and merges, and a writable output directory. The model keeps its
full 131072-row vocabulary. Omit the blend override to use mock data.

```bash
uv run --no-sync python -m torch.distributed.run \
  --nnodes=4 --nproc-per-node=4 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port=29500 \
  examples/bridge/recipes/run_recipe.py \
  --recipe megatron.bridge.models.nemotron.recipes.gb200.puzzle:nemotron_3_puzzle_pretrain_16gpu_gb200_bf16_config \
  'data.dataset.blend=[[/shared/data/my-gpt3_00_text_document],null]' \
  data.dataset.path_to_cache=/shared/runs/puzzle/data_cache \
  tokenizer.vocab_file=/shared/data/vocab.json tokenizer.merge_file=/shared/data/merges.txt \
  checkpoint.save=/shared/runs/puzzle/checkpoints checkpoint.load=/shared/runs/puzzle/checkpoints \
  logger.tensorboard_dir=/shared/runs/puzzle/tensorboard
```

Use an empty checkpoint directory for a fresh run. To continue from the latest
checkpoint, keep the same paths and append `train.train_iters=40` to raise the
total step count to 40.
