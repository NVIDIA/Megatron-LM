# Framework images with MLM-owned Bridge

Build the base and conversion Dockerfiles with the Megatron-LM repository root as the context.
The context must include a clean, complete Git checkout and its `.git` directory.
Do not use a source archive or a sparse checkout. Resolve the requested MCore
branch, tag or commit once, check out that full SHA and pass both values:

```bash
MCORE_SHA=$(git rev-parse HEAD)
docker build -f docker/framework/Dockerfile.fw_base \
  --build-arg NEMO_FW_BASE_IMAGE="$PYTORCH_IMAGE" \
  --build-arg FW_DEP_BUILDER=base --build-arg FW_BASE_FINAL=fw_toolkit_builder \
  --build-arg VLLM_WHEEL_SRC=vllm_wheel_none -t framework-base .
docker build -f docker/framework/Dockerfile.bridge \
  --build-arg BASE_IMAGE=framework-base --build-arg MCORE_SHA="$MCORE_SHA" \
  --build-arg MCORE_REF="$REQUESTED_MCORE_REF" --build-arg MBRIDGE_SHA="$SCRIPTS_SHA" \
  -t framework-bridge .
```

`Dockerfile.bridge` installs the selected root project and lock in
`/opt/Megatron-LM`, with the `bridge`, `dev`, `inference`, `training` and `te`
extras, plus `bridge-training` for standalone Bridge recipe dependencies absent
from those extras. The dedicated extra includes diffusion, multimodal, audio and
experiment-tracking dependencies without expanding the conversion-only `bridge`
extra. `dev` supplies Energon, and `training` is the current name of the
standalone project's deprecated `mlm` extra. The Linux FlashInfer cubin pin stays
in lockstep with the inference extra's FlashInfer Python pin. Regenerate the
root lock after changing these declarations. Resolution can update pins shared
with other extras; validate those resolved dependencies in the intended runtime.
The sync derives `TMS_CUDA_MAJOR` from the image's `nvcc` before building
`torch-memory-saver`. With `MBRIDGE_PRESERVE_BASE_RUNTIME=True`, it excludes
`nvidia-cudnn-frontend`, `transformer-engine` and `transformer-engine-torch`
from installation, then checks the inherited runtime package identities.
After sync, it removes only the base interpreter's `flash-attn-4` distribution.
The inherited FlashAttention-2 package stays installed, while its namespace loads
the locked virtualenv FlashAttention-4 code without an older system copy shadowing it.

The Bridge stage also builds DeepEP's `HybridEPBuffer`, `deep_ep_cpp` and
`hybrid_ep_cpp` from the pinned source revision. Its stage-local options match
the standalone Bridge image: `INSTALL_DEEPEP=True`, `REINSTALL_NVSHMEM=True`,
`APPLY_PYTORCH_LIBRARY_FINALIZER_PATCH=False` and `NVTE_CUDA_ARCHS="90;100"`.
The architecture list reaches Transformer Engine's build during the frozen sync.
DeepEP retains its separate `TORCH_CUDA_ARCH_LIST="9.0 10.0 12.0"` and multinode
RDMA support. `DEEPEP_NVCC_THREADS` optionally adds compiler threads.

The frozen sync leaves `nvidia-nvshmem-cu13` untouched so the native build owns
its installation. With `REINSTALL_NVSHMEM=True`, the image installs the selected
root lock's NVSHMEM override, currently 3.7.1, without resolving other packages.
It applies MLM's NVSHMEM compatibility backport to DeepEP. With
`REINSTALL_NVSHMEM=False`, the inherited NVSHMEM wheel must already include its
headers, `libnvshmem_host.so.3` and `libnvshmem_device.a`.
Both modes expose that wheel through
`/opt/nvshmem` and create `libnvshmem_host.so` for fabric-handle operations.
The runtime library path contains `/opt/nvshmem/lib` and the CUDA toolkit's
`lib64`, never its driver stubs. Final assembly preserves this native runtime.
`INSTALL_DEEPEP=False` skips native preparation and HybridEP import checks.
It does not remove a native installation inherited from the base image.

The optional PyTorch library-finalizer patch runs before dependency imports.
Its check verifies that cleanup does not invoke a namespace's dynamic
`__getattr__`. Bridge and final assembly also check the HybridEP API and both
extension imports through the driverless wrapper when DeepEP installation is
enabled. These build-time checks do not validate GPU communication or training.

It also installs that lock's `test` group because MLM currently declares the
conversion launcher's `nemo-run` dependency there; `torchx` is part of its locked
dependency closure. The image checks both imports before verifying the selected
package. The conversion layer also installs a
Numba/LLVM pair compatible with NumPy 2.5 without resolving or replacing the
selected lock's dependencies. Its import guard rejects incompatible combinations.
Final assembly preserves this NumPy, Numba and LLVM runtime together.
The independent pinned source in
`/opt/Megatron-Bridge` is a scripts checkout. It is not an installed distribution.
Do not run that checkout's `uv sync`, preparation dispatcher or editable install,
or add its `src` directory to `PYTHONPATH`.

Use the image-owned dispatcher for conversion. It verifies the selected source
in the worker interpreter, executes MLM's native conversion entry point and
checks provenance again afterward. The standalone scripts need no patches:

```bash
BRIDGE_SOURCE_MODE=mcore /opt/venv/bin/python -m torch.distributed.run \
  --standalone --nproc_per_node=1 \
  /opt/Megatron-LM/docker/framework/common/run_conversion.py roundtrip \
  --device gpu --hf-model /path/to/local/model --tp 1 --pp 1 --ep 1 --etp 1
```

## Final Framework assembly

`Dockerfile.fw_final` adds the pinned NeMo and NeMo-Run checkouts to the
validated conversion image. Pass `NEMO_COMMIT` and `NEMO_RUN_COMMIT` alongside
the same `MCORE_SHA`, `MCORE_REF` and `MBRIDGE_SHA` used by the conversion layer.
Its support manifest keeps both Megatron distributions excluded from dependency
installation and verifies source provenance after environment changes.

The final image defaults to root, matching Bridge's Framework image. NeMo-Run's
Kubeflow launcher creates the root-level `/nemo_run` symlink before starting the
training command. `/opt/NeMo-FW` and `/opt/venv` stay owned by UID 1000 for
launchers that explicitly select that user; those launchers must also provide
writable job paths.

The final image excludes Export-Deploy, Evaluator and `nvidia-lm-eval`, matching
Bridge's Framework assembly. The base example skips the unused vLLM wheel.
Final assembly removes `opencv-python-headless` under its existing security
policy, so declaring the Bagel dependency does not establish final-image Bagel
coverage. Validate those workloads in their intended runtime.
Ray's optional Java archive is removed, so Java workers and Python-to-Java
cross-language calls are unsupported. Python Ray workloads keep their runtime.
Framework sync preserves the inherited wandb, protobuf, sentencepiece and
OmegaConf packages instead of replacing them. The system wandb-core binary is
rebuilt against its owning interpreter's package version with patched Go modules.

Image assembly runs provenance imports through `common/with_driverless_cuda.sh`.
The wrapper exposes the native CUDA toolkit's CUDA and NVML driver stubs only
to each build-time check, including HybridEP, the revision report and final
import check. It removes the SONAME links when the command exits and does not change the image's runtime
library path. Runtime verification and conversion still use the mounted NVIDIA
driver. A successful build-time import does not validate GPU execution.

The image contains `/opt/NeMo-FW/bridge_source.json` and full revision labels.
For each conversion run, create a fresh observed report in its artifact directory:

```bash
/opt/venv/bin/python /opt/NeMo-FW/bridge_source.py --output bridge_source.json
```

The verifier checks real `AutoBridge` imports and editable distribution metadata.
Generated Python caches must match freshly compiled tracked source, including
nested code and source filenames. The comparison normalizes string interning across
interpreters while preserving non-string sharing across constants and code fields,
including name tuples, line tables and exception tables. The comparison spans nested
code objects and unordered constants. Derived local-name tuples and the legacy line
table view are covered by serialized values rather than synthetic reference edges.
Unordered matching uses shared member pools and iterative
rollback, without retaining a copied pool for each choice. It rejects caches that
exceed one million matching steps. An unusually ambiguous valid cache can hit this
fail-closed work limit. Malformed, trailing or altered bytecode still fails verification.
Fixture tests verify the guard's behavior, not a real image or conversion run:

```bash
python -m unittest discover -s docker/framework/tests -v
```

## Runtime limits and activation prerequisites

MLM's current Bridge package provides conversion APIs. It does not provide the
standalone `training`, `recipes`, `perf_recipes` or `diffusion` APIs. These images
are not a drop-in replacement for standalone Bridge training jobs.

The final assembly also needs validated runtime dependencies,
including FlashAttention-4, Transformer Engine and system and virtualenv wandb.
The conversion layer builds DeepEP and selects the locked Transformer Engine
runtime; FlashAttention-4 still needs its chosen runtime layer. Before activating
this image stack, validate those dependencies in its chosen runtime layer and
run the final import and security checks. Keep legacy training jobs on
their existing image until their API migration is separately complete.

Real image-build, nightly and release source-selection runs remain required;
CPU context, syntax and fixture tests do not satisfy those execution criteria.

## Code provenance

The Framework base Dockerfile and its support inputs are adapted from
[NVIDIA-NeMo/Megatron-Bridge](https://github.com/NVIDIA-NeMo/Megatron-Bridge/tree/88c69034ade976b6fa21e9851c4d56b1274cb2ee/docker)
at `88c69034ade976b6fa21e9851c4d56b1274cb2ee`, licensed under Apache-2.0.
Final assembly dependency and security alignment is adapted from
[Bridge commit `ac435bacf28ebce7227946efb11db05544988715`](https://github.com/NVIDIA-NeMo/Megatron-Bridge/commit/ac435bacf28ebce7227946efb11db05544988715).
The DeepEP build and optional finalizer patch are adapted from revision
`88c69034ade976b6fa21e9851c4d56b1274cb2ee`'s `docker/Dockerfile.ci` and
`docker/patches/`. The NVSHMEM compatibility backport
comes from [MLM's DeepEP patch](https://github.com/NVIDIA/Megatron-LM/blob/f43826c55a1314637f455665e387e3ceed1da5d6/docker/patches/deepep-nvshmem.patch).
Each migrated file retains its original notices and identifies its source path.
The root project adds the opt-in `bridge-training` extra. Its generated root
lock must include that extra before building. Existing extras and builders keep
their dependency declarations.
