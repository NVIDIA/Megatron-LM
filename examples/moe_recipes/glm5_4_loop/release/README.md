# GLM-5.4 text training on GB300 GPUs

[Measured results](RESULTS.md) · [Worker launcher](run.py) · [Model and recipe options](recipe.py) · [Timing summary](summarize.py) · [SendRecv analysis](pp_exposure.py)

**Loop GTP uses PP1.** The launcher uses `pp1`, `pp4` and `pp7` for the number of pipeline stages. MoK and EPCO are the expert backends. At 1M, PP1 runs four independent replicas with CP64. Ring PP4 runs one replica with CP64, three physical chunks per stage and four logical visits. Both 1M configurations use TP1, EP64, expert GTP1 and 16,384 rows per GPU per microbatch.

These are throughput experiments on randomly initialized weights and packed synthetic text. The released two-pass residual gates, trained indexer, MXFP8, LayerWise Muon and FP32 weight-gradient accumulation and reduction are enabled. Forced expert balancing, the fast indexer and the seven visits to the shared MTP block are performance settings. These results do not establish convergence or BF16 reference parity.

## Inspect a command on a CPU

Run from the repository root with Python and PyYAML. The dry run creates no directories and prints the environment and complete command of one rank.

```bash
R=examples/moe_recipes/glm5_4_loop/release
python3 "$R/run.py" pp1 1m epco --r2-live 16 --gbs 8 --dry-run
python3 "$R/run.py" pp4 1m epco --gtp 8 --live 21 --kv-prefetch --profile --rank 128 --dry-run
python3 "$R/test_release.py"
python3 "$R/test_summary.py"
python3 "$R/test_pp_exposure.py"
```

## Prepare the runtime

Use a Linux aarch64 GB300 environment with the compiled operators visible in each worker. The measured software stack was Python 3.12, PyTorch 2.12.0a0 (NV 26.04), CUDA 13.2, cuDNN 9.21, cuDNN frontend 1.35.1, CUTLASS DSL 4.9.0, NCCL 2.32.3 and [Transformer Engine d86ae3f0](https://github.com/NVIDIA/TransformerEngine/tree/d86ae3f0eb59ec22bd104b9d46bc18e50448d4e5). Use the same stack for both backends.

1. Build TE with its pinned NCCL EP submodule [0bf23f10](https://github.com/NVIDIA/nccl-extensions/tree/0bf23f10afa5c9ea7e39172aca38a571a8d2624f) and the same NCCL at build time and runtime. In the TE source tree set `NVTE_FRAMEWORK=pytorch`, `NVTE_WITH_NCCL_EP=1`, `NVTE_WITH_CUTEDSL=1` and `NVTE_CUDA_ARCHS=100`. Expose the extension build through `NCCL_EP_HOME`. Check which `libnccl.so.2` is loaded. The version reported at PyTorch build time can differ.
2. Install the MoK, Emerging Optimizers, DeepSelect and DeepGEMM builds identified by the [GLM-5.2 dependency manifest](../../glm5_2/README.md). The release runs use the newer frontend, DSL and TE versions above. Keep older frontend and DSL overlays off the Python path. The measured stack also included FlashAttention 2.7.4.post1 with the CuTe package from FlashAttention 4.0.0b29, apache-tvm-ffi 0.1.16 and quack-kernels 0.6.5. Some compiled dependencies require separate artifact access. This repository does not distribute the binaries or the container.
3. Build dataset helpers with `make -C megatron/core/datasets`. Make all dependencies available through the same environment on every host. Set `DG_JIT_CACHE_DIR` to a writable cache for this stack. Optionally set `GLM52_BINDPCIE` to the executable used for GPU-local CPU binding. Use a fresh `GLM_RUN_DIR` for each run and install Nsight Systems if using `--profile`.

## Launch on an allocation

For PP1 and PP4, use 64 nodes with four GPUs each. Rank order matters. Every contiguous set of 64 global ranks should occupy one high-bandwidth NVLink domain. In PP4 that is one pipeline stage per domain. Check placement before running. Use the same allocation, node order, runtime and binding for a comparison. [PP7 uses 56 nodes](#128k-ring-pp7).

Run one `torchrun` **per node**, setting `NODE_RANK` to 0–63 on the corresponding host. The rendezvous address and port must be shared by all nodes. The launcher does not request nodes.

```bash
export GLM_RUN_DIR=/path/to/new/shared/run
export MASTER_ADDR=address-of-rank-zero
export MASTER_PORT=29500
R=examples/moe_recipes/glm5_4_loop/release
torchrun --nnodes=64 --nproc-per-node=4 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  "$R/run.py" pp1 1m epco --r2-live 16 --gbs 8 --profile
```

Alternatively run the following **once inside a 64-node Slurm allocation** after setting the runtime environment. This example starts one training process per GPU directly. Do not nest a second four-process launcher inside each worker.

```bash
set -euo pipefail
export GLM_RUN_DIR=/path/to/new/shared/pp4-run
mkdir -p "$GLM_RUN_DIR"
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | sed -n '1p')
export MASTER_PORT=29500
srun --nodes=64 --ntasks=256 --ntasks-per-node=4 --distribution=block:block \
  --gpu-bind=none --kill-on-bad-exit=1 bash -ec '
    export RANK=$SLURM_PROCID LOCAL_RANK=$SLURM_LOCALID WORLD_SIZE=$SLURM_NTASKS
    export LOCAL_WORLD_SIZE=4 NODE_RANK=$SLURM_NODEID
    exec python3 examples/moe_recipes/glm5_4_loop/release/run.py "$@"
  ' _ pp4 1m epco --gtp 8 --live 21 --kv-prefetch --gbs 8 --profile \
  2>&1 | tee "$GLM_RUN_DIR/train.log"
```

The Slurm example assumes block-ordered allocation hosts with task zero on the first host. Where rank zero is assigned differently, use its actual address. Make sure the job environment exposes the full four-GPU node to each task. Run each variant as a new process group.

### 128K Ring PP7

Use 56 four-GPU nodes. Keep each consecutive group of 32 ranks within a single NVLink domain. Check actual device UUIDs, process-group membership and the pipeline stage on every rank. Multiple groups can fit in one domain. The sequence has 126,977 valid tokens in 131,072 positions and each GPU receives 4,096 padded rows. The run uses GBS64, MBS1, TP1, CP32, EP32, GTP1 and EGTP1. Each rank owns eight experts. The 36,864-row receive capacity includes alignment slack and overflow must abort.

This partition uses seven stages, three physical chunks per stage, four logical traversals and groups of eight microbatches. The prelude splits 2/4/4/4/4/4/4, each core pass splits 5/3/4/5/5/5/1 and the coda splits 4/6/5/4/4/1/0. MTP depths split 3+4 on the last two stages. The first configuration retains all trunk visits and uses selective LayerNorm recomputation. The repeated MTP forward keeps its per-invocation selection and KV tensors separate from the static CP layout memos shared across steps.

Run one command per node with the same unique experiment name on all workers. Assign a different name and output directory to each arm. The native W&B writer records on the last rank. Offline logging needs no credentials on the compute nodes.

```bash
export WANDB_MODE=offline
R=examples/moe_recipes/glm5_4_loop/release
torchrun --nnodes=56 --nproc-per-node=4 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  "$R/run.py" pp7 128k epco --layout even --selective --profile \
  --wandb-entity "$WANDB_ENTITY" --wandb-project "$WANDB_PROJECT" \
  --wandb-exp-name "$RUN_ID"
```

The command above uses [the successful 1143281 configuration](RESULTS.md#128k-ring-pp7-on-224-gb300-gpus). The initial partition described above failed during capture. The `even` layout keeps the prelude and uses four blocks per stage in both core passes, coda 4/3/4/4/6/3/0 and MTP 6+1. The `--selective` switch adds MLA up-projection replay. Both layouts keep the full-block replay plan off.

The three tracking arguments also work with PP1 and PP4. The launcher uses the experiment name as the run ID and saves W&B files beneath `$GLM_RUN_DIR/wandb`. After the writer finishes, sync the corresponding offline run from an authenticated host. Check the uploaded loss, gradient norm, iteration times and step count against the training log. Keep credentials outside command arguments and recorded environment files.

For PP7 use `python3 "$R/summarize.py" 128k "$GLM_RUN_DIR/train.log" --world-size 224`. The useful work at GBS64 is the 256-GPU reference work times 256/224 per GPU. The global numerator for valid tokens/s remains 8,126,528. The default U33 profile ranks are 0, 32, 64, 96, 128, 160 and 192.

### Choose a variant

Pass the following arguments after `run.py`. Omit `--profile` for 32 unprofiled updates. `--profile` adds one separate update, U33, and wraps only the chosen ranks with `nsys profile`.

| Purpose | Arguments |
|---|---|
| Short-context comparison | `pp1 4k mok` or `pp4 128k epco`. Both schedules accept `4k` and `128k` with either backend |
| 1M controls | `pp1 1m epco`, `pp1 1m mok`, `pp4 1m epco`, `pp4 1m mok` |
| PP1 with more activation memory | `pp1 1m epco --r2-live 16`. Use `17` to reproduce the higher-memory point |
| PP4 with local KV | `pp4 1m epco --gtp 8 --live 21 --kv-prefetch` |
| Isolate PP4 selective recomputation | `pp4 1m mok --gtp 8 --live 16`, add `--selective`, then add `--kv-prefetch` |
| MoK macrobatches | `pp4 1m mok --gtp 4 --live 12 --macrobatch-size 16384` and `131072` |
| Reserve SMs for other streams | `pp1 1m epco --reserved-sms 0`, then 8, 16 or 32 with identical options |
| GTP batch sweep | Append `--gbs 8`, `--gbs 16` or `--gbs 32` to `pp1 1m epco --r2-live 16` |
| Ring PP4 batch sweep | Use `pp4 1m epco --gtp 8 --live 21 --kv-prefetch` for GBS8/16. Use `pp4 1m epco --gtp 8 --live 20 --kv-prefetch` for GBS8/32. Add the corresponding `--gbs` and `--profile` arguments. |

In PP4, `--live` chooses a preset or a slash-separated matrix with one row per stage. Each row counts complete retained blocks in Prelude, R1, R2 and Coda order. The Coda uses a prefix, while R1 and R2 use suffixes. For instance, `--live 21` resolves to `0,0,2,4/0,0,1,4/0,2,0,4/0,0,4,0`. The architecture has 78 physical blocks and 106 visits. MTP and gates have their own checkpoint rules. A retained block avoids full-block replay. The selective policy may still recompute its LayerNorms and absorbed query projection.

At 1M, PP1 uses eager execution, GTP32 and two microbatches per replica at GBS8. `--r2-live` combines MoE activation offload with per-range KV prefetch. PP4 uses full-iteration CUDA graphs, GTP1 by default, a four-microbatch group and eight microbatches at GBS8. Dense GTP4 and GTP8 enable MoE activation offload in the PP4 recipes. Each schedule uses a separate weight group and the native CP group. Packed KV sharding for cross-pass sharing is distinct from the backward KV gather option.

The [paired 1M batch measurements](RESULTS.md#ring-pp4-at-gbs32) include a separate GBS8 control per allocation. The 21-visit GBS32 trial failed at optimizer capture. The 20-visit layout retains one fewer R2 block on stage 0 and keeps all other stage counts unchanged.

## Summarize and profile

Keep the complete stdout log, including packed-sequence statistics. The summary checks document counts and lengths and includes every update from U13 through U32, including GC. It reports useful forward and backward work on valid tokens and excludes padded rows and recomputation. These are fixed workload constants for this model and input distribution. The work per GPU at 1M is `18,052.029776 × GBS / 8` TFLOP. Tokens/s/GPU uses `1,015,809 × GBS / 256` valid tokens per update. Each rate divides by the measured step time. Pooled throughput uses the total work divided by total elapsed time.

```bash
R=examples/moe_recipes/glm5_4_loop/release
python3 "$R/summarize.py" 1m "$GLM_RUN_DIR/train.log"
cd "$GLM_RUN_DIR/nsys"
for file in rank*.nsys-rep; do
  nsys export --type sqlite --output "${file%.nsys-rep}.sqlite" "$file"
done
```

PP1 at 1M captures ranks 0, 63, 64 and 127. PP4 captures ranks 0, 64, 128 and 192. From the repository root run the standalone interval analysis on PP4.

```bash
R=examples/moe_recipes/glm5_4_loop/release
python3 "$R/pp_exposure.py" "$GLM_RUN_DIR"/nsys/rank{0,64,128,192}.sqlite \
  --ddp-rs 4 3 2 2 --csv "$GLM_RUN_DIR/stages.csv"
```

The DDP counts in this command apply to the verified GTP8 PP4 layout. For an unknown layout omit `--ddp-rs` or derive the actual counts from the gradient buckets. The script reports the union of SendRecv intervals and the portion with no other recorded GPU work. A long SendRecv can include waiting for a peer to enter a matching operation. See [the stage analysis](RESULTS.md#pipeline-exposure) for the limits of this measurement.
