# Qwen3.8-Flash-Next vision-language SFT at 131,072 tokens

This opt-in recipe loads the released Qwen4-Exp vision-language model through the in-tree Bridge. The decoder trains with BF16, Megatron FSDP v2 full sharding, CP8, EP8, TP1, PP1 and expert TP1. On 32 GPUs this gives four independent data-parallel samples per step at the default global batch size. The frozen vision tower and merger run locally on each CP rank. The n-gram table is frozen and row-sharded over EP. The QSA indexer retains the release Bridge's frozen policy. The other decoder parameters train against shifted assistant tokens. The source's auxiliary MTP head is outside this Bridge model's SFT loss.

## Prepare the inputs

Use a prepared shared uv environment with a compatible CUDA driver, Transformer Engine, FLA, PyTorch FlexAttention and Megatron FSDP v2. All workers need the checkout, media, dataset and checkpoint directories on shared storage. Use the same HF revision for preparation, tokenization and training. A local HF snapshot avoids repeated downloads on the training nodes.

```bash
export HF_MODEL=/shared/models/Qwen3.8-Flash-Next
export RELEASE_CHECKPOINT=/shared/checkpoints/qwen4-release
export SFT_CHECKPOINT=/shared/checkpoints/qwen4-sft
export CHAT_JSONL=/shared/data/qwen4-131k.jsonl
pkg=megatron.bridge.models.qwen.modeling_qwen4_exp
launcher=megatron/bridge/models/qwen/modeling_qwen4_exp/launch.sh

uv run --no-sync python -m "$pkg.data" --hf-model "$HF_MODEL" --output "$CHAT_JSONL"
```

The fixture command creates an RGB image and one conversation, then measures its length with the HF multimodal processor. With the release processor the conversation has 131,072 real positions, including 130,934 ordinary repeated color observations and 64 image positions. The assistant supplies the answer. Input lengths include prompt, image and template positions. The loss mask selects only assistant content and the turn terminator.

For real conversations, use HF-style JSONL records with a `messages` array. Media paths resolve relative to the JSONL file. Each record supplies one microbatch. To pack multiple independent conversations in a row, put their message records in a `documents` array. Each document requires its own assistant answer. The collator applies the release chat template, preserves media order, pads each document to a multiple of twice CP, and rejects an over-capacity row. Supervision ends at the document boundary.

```json
{"messages":[{"role":"user","content":[{"type":"image","url":"scene.png"},{"type":"text","text":"Which color dominates?"}]},{"role":"assistant","content":"Red."}]}
```

## Run the 32-GPU check

From the repository root, with four eight-GPU nodes allocated, start one launcher per node. Run each command after the preceding job succeeds. For eight four-GPU nodes, export `NPROC_PER_NODE=4` and change each `srun` to `--nodes=8 --ntasks=8 --ntasks-per-node=1`. Both layouts supply the same 32 logical ranks. Under Slurm the launcher reads the host list and node rank. Other schedulers can supply `NNODES`, `NODE_RANK`, `NPROC_PER_NODE`, `MASTER_ADDR` and `MASTER_PORT`. For a Hub source set `HF_MODEL=Qwen/Qwen3.8-Flash-Next` and `HF_REVISION` to the desired immutable revision. Pass the corresponding `--hf-revision` to the fixture command.

```bash
srun --nodes=4 --ntasks=4 --ntasks-per-node=1 bash "$launcher" prepare
srun --nodes=4 --ntasks=4 --ntasks-per-node=1 bash "$launcher" train
srun --nodes=4 --ntasks=4 --ntasks-per-node=1 bash "$launcher" resume
```

Preparation requires an empty destination. It materializes mapped parameters and persistent buffers on their EP owners, applies the existing HF weight mappings, wraps the result with the native MFSDPv2 builder and writes a weights-only `fsdp_dtensor` release checkpoint. Budget for the unwrapped, EP-partitioned model during this one-time conversion. Ordinary training uses meta initialization and loads already-distributed weights strictly. Keep the prepared release in a separate directory. The training command uses it when the training directory has no tracker. After step 3 the resume command loads the training checkpoint, optimizer, scheduler and consumed-sample count and runs step 4.

For an independent restart comparison, use a fresh `SFT_CHECKPOINT` and append `--train-iters 4` to the train launcher. Keep allocation, input order, optimizer and precision identical. Compare step 4 loss, gradient norm and updated tensors to the resumed run within the precision tolerance established by the reduced parity test. Each step logs real and supervised token counts, the longest real document, global and per-GPU real tokens per second, and maximum allocated and reserved GiB across all ranks. The sparse layer count is the minimum number of QSA layers that completed a sparse forward on any worker. The 131,072-token fixture should exercise all 12 QSA layers. For four copies of the single-document fixture the expected count is 524,288 real positions per iteration. Compare memory and throughput only on the same hardware, input and resolved topology.

On one four-GPU node, run the reduced-model check before the full release run. It loads identical weights into CP1 and CP2 with EP2, compares logits and trainable gradients, and compares the next optimizer step across a strict distributed checkpoint restart.

```bash
uv run --no-sync python -m torch.distributed.run --standalone --nproc-per-node=4 \
  -m pytest -q megatron/bridge/models/qwen/modeling_qwen4_exp/test_distributed_sft.py
```

The training loss projects only locally supervised rows into the vocabulary. A rank with no targets still executes the output layer and contributes zero gradient. Peak memory therefore also depends on the number of assistant targets in the longest pack. Full-release GPU memory and throughput require a cluster run.
