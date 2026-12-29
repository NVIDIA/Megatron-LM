# ERNIE 5.5 Flash in Megatron-LM

Use the [in-tree ERNIE model](../../../megatron/bridge/models/ernie/) with Megatron-LM's
native training loop. The model, tokenizer template, SFT data, loss, training step and
recipes are in the same checkout. The standalone Megatron-Bridge distribution also
provides the `megatron.bridge` package. Use an environment without that distribution.

## Setup

Run the commands below at the root of this checkout, inside an environment with the
Megatron-LM training dependencies, including Transformer Engine, Transformers, OmegaConf
and the cuDNN DSA kernels. Use the dev implementation of DSv4 hybrid attention. The H
layers require its grouped output gate. Supported inputs are the FP8 and BF16 base
checkpoints of ERNIE 5.5 Flash. The preview checkpoint has a different MTP layout.

```bash
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export EXAMPLES="$PWD/examples/bridge/ernie55"
python -c 'import megatron.bridge, megatron.core; print(megatron.bridge.__file__, megatron.core.__file__)'
```

Both paths should point to this checkout. The [256K guide](README-256k.md) covers
the optional standalone MoK package, cuTeMoK and the architecture-specific CUDA head.

The standard SFT recipes use grouped GEMMs. The optimized 256K MoK recipe
also needs routed-only SiTU and split expert weights. The standalone backend
supports an optional bounded workspace.
The ARM64 dev image builds [MoK b436379](https://github.com/QiZhangNV/mixture-of-kittens/pull/11).
Check both the owner-only and replicated paths in a fresh four-GPU process
on GB200 or GB300. The test compares outputs, input gradients, gate gradients
and the FP32 gradients on the logical owners through checkpoint replay.

```bash
torchrun --standalone --nproc-per-node=4 -m pytest -q \
  tests/unit_tests/bridge/ernie/test_ernie55_mok_virtual_experts.py
```

## Select a recipe

| Recipe | GPUs | Row length | CP | EP | PP |
|---|---:|---:|---:|---:|---:|
| `ernie55_sft_64gpu_gb300_bf16_config` | 64 GB300 | 262144 | 64 | 64 | 1 |
| `ernie55_sft_64gpu_gb200_bf16_config` | 64 GB200 | 16384 | 8 | 64 | 1 |
| `ernie55_sft_128gpu_h100_bf16_config` | 128 H100 | 4096 | 1 | 16 | 8 |
| `ernie55_pretrain_256k_64gpu_gb300_bf16_config` | 64 GB300 | 262144 | 16 | 64 | 1 |

The launcher validates a recipe without allocating the full model when given
`--dry-run`. With no `ERNIE55_HF_PATH`, this uses a synthetic architecture for
configuration checks. Choose the actual HF directory for a checkpoint run.

```bash
python "$EXAMPLES/run_recipe.py" --recipe ernie55_sft_64gpu_gb300_bf16_config \
  --dry-run logger.save_config_filepath=/tmp/ernie55-sft.yaml
```

## Fine-tune a converted checkpoint

Prepare `HF` as an existing base checkpoint directory and choose a new directory
for `CKPT` on a shared filesystem. The conversion runs once on four GPUs.

```bash
export HF=/checkpoints/ernie55-base
export CKPT=/checkpoints/ernie55-torch-dist
torchrun --standalone --nproc-per-node=4 "$EXAMPLES/benchmark_256k.py" convert "$HF" "$CKPT"
export ERNIE55_HF_PATH="$HF"
python "$EXAMPLES/convert_sft_jsonl.py" --input /data/conversations.jsonl \
  --output /data/ernie55.jsonl --tokenizer "$HF" --loss assistant
```

Rows may contain `messages` or prompt/completion text. Pre-tokenized rows use
`input_ids` and `labels` of equal length, with `-100` for unsupervised targets.
The loader shifts labels within a document. The batch builder masks padding and
partitions each document before the model step. The per-row LM and MTP losses
normalize across the CP group.

For the default 16 nodes with four GB300 GPUs per node, set `CONTAINER_IMAGE`,
`CONTAINER_MOUNTS` and a shared `WORKSPACE` visible to the container. Use a new
output directory for each fine-tune. The checkpoint supplied to `CKPT` provides
the weights. The HF directory provides architecture and tokenizer metadata.

```bash
export MEGATRON_LM_PATH="$PWD" DATA_PATH=/data/ernie55.jsonl
export RUN_NAME=ernie55-sft-01
sbatch "$EXAMPLES/train_slurm.sh"
```

The [recipe entry point](run_recipe.py) accepts dotted overrides. The launcher
maps legacy model fields to the typed model or its transformer configuration,
and maps dataset options to `data.ernie55` and `data.dataloader`.
It calls [the training adapter](../../../megatron/bridge/models/ernie/training/)
to register ERNIE's forward step and gradient finalization with
`megatron.training`. Use this entry point for mixed H/D training. During
`pretrain()`, the adapter temporarily binds the native loop's FLOPs estimator,
indexer logger and, when enabled, TE graph helper. It restores the original
references on return or exception. Run one training job per process.

## Implementation and validation

The ERNIE decoder and MTP layers tie their parameter objects, including MoK aliases.
Each training forward owns the packed metadata used for top-k reuse. Its checkpoint
closures retain this metadata until replay. Reusing a batch description for a
later microbatch creates fresh selection state. The original metadata, global
checkpoint engine and other models remain independent.

| Concern | Shared implementation | ERNIE implementation in Bridge |
|---|---|---|
| Context parallelism | [DSv4 layouts](../../../megatron/core/transformer/experimental_attention_variant/csa_utils/cp_utils.py) compute row ownership, halo exchange and position IDs. | Choose the H-layer layout and partition each packed microbatch. |
| DSA replay | The cuDNN indexer computes selected scores and sparse-loss gradients. | [Checkpoint replay](../../../megatron/bridge/models/ernie/modeling_ernie55/checkpoint_topk.py) stores loss-order slots per layer and forward, sorts attention IDs and recomputes the loss on replay. |
| Expert placement | [MoK](../../../megatron/core/transformer/moe/megakernel/mok/virtual_layout.py) maps logical experts to physical slots and returns replica gradients to the owners before DDP. | Select the backend and tie decoder and MTP weights. |
| Router bias | The default router uses integer counts. | [The ERNIE finalizer](../../../megatron/bridge/models/ernie/modeling_ernie55/router_bias_counts.py) optionally restores contiguous CP ownership, then reduces BF16 counts and preserves rounded ties. |
| Training | The native loop validates loss, accepts model-defined layer costs and resolves graph helpers through the allowlist. DDP can reduce dense gradients to their optimizer owners. | Count D-layer work with the model's own projection widths, average indexer loss across logical layers and MTP depths, and choose graph, optimizer and loss settings. |

[Bridge regression tests](../../../tests/unit_tests/bridge/ernie/) include CPU,
distributed and CUDA checks. The [zigzag tests](../../../tests/unit_tests/transformer/experimental_attention_variant/test_dsv4_zigzag_cp.py)
cover empty compression maps and quantized KV alignment. MoK replica kernels
require a compatible NVLink-connected Blackwell group. An H100 run cannot certify
those kernels or the throughput of a 64-GPU run.

The conversion baseline comes from [Megatron-LM #10792](https://github.com/NVIDIA/Megatron-LM/pull/10792).
The training and benchmark code adapts [the original ERNIE training work](https://github.com/NVIDIA-NeMo/Megatron-Bridge/pull/7000).
