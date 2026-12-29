# Run the GLM Loop benchmarks

Use the [GLM-5.4 release launcher](release/README.md) for PP1 and Ring PP4
with MoK or EPCO, including the 1M CP64 runs. This page covers the original recipes.

Run from the root of this Megatron-LM checkout. All profiles use mock packed data, one rank per GB300 and four GPUs per node. The table lists the measured runtime for each set of profiles.

| Profiles in `gb300/` | Nodes × GPUs | Runtime |
|---|---:|---|
| `pp7_4k.yaml`, `pp7_128k.yaml`, `pp7_1m.yaml` | 56 × 4 | GLM-5.2 image, digest `e598e2a568fb…` |
| `dp_4k.yaml`, `dp_adamw_128k.yaml`, both `dp_zero3_adamw_128k*.yaml` | 64 × 4 | Same GLM-5.2 image |
| `dp_128k.yaml`, `dp_1m.yaml` (Muon) | 64 × 4 | `dsv4-gb300-torch2604-fusedfe1280-te2202.sqsh`, CUDA 13.2, PyTorch `2.12.0a0+0291f960b6.nv26.04.48445190`, Transformer Engine `2.20.2+44f31bbe` |

Use the GLM-5.2 artifact trees for MoK, Emerging Optimizers, DeepSelect and DeepGEMM. The GLM-5.2 recipe documents the container digest, dependency revisions, hashes, artifact access and NUMA binding with `bindpcie`. The long-context Muon DP measurements used the separate runtime listed above. [GLM-5.2 runtime and setup](../glm5_2/README.md)

## Select and inspect a profile

Set absolute paths visible at the same location inside each node's container. The DeepGEMM cache is shared across ranks for a given runtime stack. Use a new output directory for each run.

```bash
export GLM52_DEPENDENCIES=/absolute/path/to/deps-fe131-dsl46
export GLM52_DEEPSELECT=/absolute/path/to/deps-deepselect
export GLM52_DEEPGEMM=/absolute/path/to/deps-deepgemm
export DG_JIT_CACHE_DIR=/absolute/path/to/runtime-specific-deepgemm-cache
export GLM_RUN_DIR=/absolute/path/to/new-run
export GLM52_BINDPCIE=/absolute/path/to/bindpcie
export GLM_LOOP_DIR=examples/moe_recipes/glm5_4_loop
export GLM_PROFILE=pp7_128k
# For the 256-GPU Muon DP comparison use GLM_PROFILE=dp_128k and its runtime.
export GLM_RECIPE="${GLM_LOOP_DIR}/gb300/${GLM_PROFILE}.yaml"
mkdir -p "${GLM_RUN_DIR}/wandb" "${DG_JIT_CACHE_DIR}"

# Optional W&B logging. Supply credentials for the selected project in the container.
export WANDB_PROJECT=glm-loop-gb300
export WANDB_NAME="${GLM_PROFILE}-$(basename "${GLM_RUN_DIR}")"
python3 "${GLM_LOOP_DIR}/run.py" "${GLM_RECIPE}" --dry-run
```

The dry run requires Python and PyYAML. It prints the resolved `pretrain_hybrid.py` command, including the native W&B flags when `WANDB_PROJECT` is set. Set `WANDB_ENTITY` to target a specific team. TensorBoard events go to `${GLM_RUN_DIR}/tensorboard`.

## Launch inside a Slurm allocation with Pyxis

Allocate 56 exclusive four-GPU nodes for PP7 and 64 for DP. Place each consecutive group of 32 ranks (eight nodes) for PP7 or 64 ranks (16 nodes) for DP within an NVLink domain. Use the GLM-5.2 placement probe with `--ranks 224 --ranks-per-stage 32` for PP7 or `--ranks 256 --ranks-per-stage 64` for DP. [Placement probe](../glm5_2/check_placement.py)

In the allocation, select the SquashFS image for the profile and list each filesystem that holds the checkout, dependencies, caches, outputs and `bindpcie` as a Pyxis bind mount. Run the following in Bash. It starts four ranks per node in block order and gives each rank its own temporary directory and compilation caches.

```bash
export GLM_IMAGE=/absolute/path/to/profile-runtime.sqsh
export GLM_MOUNTS=/absolute/shared/filesystem:/absolute/shared/filesystem
case "${GLM_PROFILE}" in
  pp7_*) GLM_NODES=56 ;;
  dp_*)  GLM_NODES=64 ;;
esac
GLM_CONTAINER=(--container-image="${GLM_IMAGE}" --container-mounts="${GLM_MOUNTS}"
               --container-workdir="${PWD}" --no-container-mount-home)
export GLM_MASTER_ADDR=$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)
export GLM_MASTER_PORT=29500  # choose an available port on the first node

srun --nodes=1 --ntasks=1 "${GLM_CONTAINER[@]}" make -C megatron/core/datasets
srun --nodes=1 --ntasks=1 --gpus-per-task=1 "${GLM_CONTAINER[@]}" \
    python3 "${GLM_LOOP_DIR}/run.py" "${GLM_RECIPE}" --prewarm-deepgemm

srun --nodes="${GLM_NODES}" --ntasks="$((4 * GLM_NODES))" --ntasks-per-node=4 \
    --gpus-per-node=4 --gpu-bind=none --distribution=block:block --mpi=pmix \
    --kill-on-bad-exit=1 --output="${GLM_RUN_DIR}/train-%j.%s.log" \
    "${GLM_CONTAINER[@]}" bash -c '
      set -eu
      export RANK=${SLURM_PROCID} WORLD_SIZE=${SLURM_NTASKS}
      export LOCAL_RANK=${SLURM_LOCALID} LOCAL_WORLD_SIZE=4 OMP_NUM_THREADS=1
      export MASTER_ADDR=${GLM_MASTER_ADDR} MASTER_PORT=${GLM_MASTER_PORT}
      export TMPDIR=/tmp/glm-loop-${SLURM_JOB_ID}.${SLURM_STEP_ID}/rank-${LOCAL_RANK}
      cache=${GLM_RUN_DIR}/jit-cache/${SLURM_JOB_ID}.${SLURM_STEP_ID}/rank-${RANK}
      export TRITON_CACHE_DIR=${cache}/triton CUTE_DSL_CACHE_DIR=${cache}/cute
      export TORCHINDUCTOR_CACHE_DIR=${cache}/inductor
      mkdir -p "${TMPDIR}" "${TRITON_CACHE_DIR}" "${CUTE_DSL_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}"
      exec "${GLM52_BINDPCIE}" python3 "${GLM_LOOP_DIR}/run.py" "${GLM_RECIPE}"
    '
```

For throughput comparisons use the optimizer-update windows in the [measurement table](README.md). The 128K PP7 profile reserves update 13 for Nsight Systems. Its reported throughput uses updates 5–12.
