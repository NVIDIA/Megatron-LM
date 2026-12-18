<div align="center">

Megatron-LM and Megatron Core
=============================

<h4>GPU-optimized library for training transformer models at scale</h4>

[![Documentation](https://img.shields.io/badge/docs-latest-brightgreen.svg?style=flat)](https://docs.nvidia.com/megatron-core/developer-guide/latest/index.html)
[![version](https://img.shields.io/badge/release-0.19.0-green)](https://github.com/NVIDIA/Megatron-LM/releases)
[![license](https://img.shields.io/badge/license-Apache-blue)](./LICENSE)

<div align="left">

## About

This repository contains two components: **Megatron-LM** and **Megatron Core**.

**Megatron-LM** is a reference example that includes Megatron Core plus pre-configured training scripts, ideal for research teams, learning distributed training, and quick experimentation.

**Megatron Core** is a composable library with GPU-optimized building blocks for custom training frameworks. It provides transformer building blocks, advanced parallelism strategies (TP, PP, DP, EP, and CP), mixed precision support (FP16, BF16, FP8, and FP4), and model architectures, ideal for framework developers and ML engineers building custom training pipelines.

**[Megatron Bridge](https://github.com/NVIDIA-NeMo/Megatron-Bridge)** provides bidirectional Hugging Face ↔ Megatron checkpoint conversion with production-ready recipes.

## Getting Started

**Compatibility:** Python **3.12+** and PyTorch **2.6.0+** recommended. For source development, the tested NGC PyTorch base images are pinned in [docker/.ngc_version.dev](https://github.com/sbhavani/Megatron-LM/blob/codex/readme-refresh/docker/.ngc_version.dev) and [docker/.ngc_version.lts](https://github.com/sbhavani/Megatron-LM/blob/codex/readme-refresh/docker/.ngc_version.lts).

**Install from PyPI:**

```bash
uv pip install megatron-core
```

**Or clone and install from source:**

```bash
git clone https://github.com/NVIDIA/Megatron-LM.git
cd Megatron-LM
uv pip install -e .
```

> **Note:** Building from source can use a lot of memory. If the build runs out of memory, limit parallel compilation jobs by setting `MAX_JOBS` (for example, `MAX_JOBS=4 uv pip install -e .`).

For NVIDIA GPU Cloud (NGC) container setup and all installation options, review the **[Installation Guide](https://docs.nvidia.com/megatron-core/developer-guide/latest/get-started/install.html)**.

- **[Your First Training Run](https://docs.nvidia.com/megatron-core/developer-guide/latest/get-started/quickstart.html)** - End-to-end training examples with data preparation
- **[Parallelism Strategies](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/parallelism-guide.html)** - Scale training across GPUs with TP, PP, DP, EP, and CP
- **[Contribution Guide](https://docs.nvidia.com/megatron-core/developer-guide/latest/developer/contribute.html)** - How to contribute to Megatron Core
- **[Style Guide](style-guide.md)** - Python style overrides

# Latest News

- **[2026/12]** **[Generalized Tensor Parallelism: Powering Trillion-Parameter LLM Training at 10+ EFLOP/s](https://arxiv.org/abs/2611.32057)** - Unifies DP, TP, SP, CP, and FSDP with per-GEMM rematerialization, reaching 13.0 EFLOP/s on 12,288 GB300 GPUs. Supports BF16/MXFP8/NVFP4, CUDA Graphs, Adam/Muon, and Dynamic CP; see the [GTP guide](docs/api-guide/core/generalized_tensor_parallel.md).
- **[2026/12]** **Megatron Bridge contributions are now welcome in Megatron-LM!** Please submit new features and improvements directly to this repository. Explore the [`megatron/bridge/`](megatron/bridge/) folder and see the [migration guide](https://docs.nvidia.com/nemo/megatron-bridge/nightly/unified-megatron.html) for details.
- **[2026/11]** **Megatron Bridge will be merged into the Megatron-LM repository.** See [Unified Megatron-LM](https://docs.nvidia.com/nemo/megatron-bridge/nightly/unified-megatron.html) for more details.
- **[2026/11]** **[The Ultimate MoE Training Handbook](https://huggingface.co/spaces/huggingface/moe-blogpost)** - Hugging Face's hands-on guide to training MoE models with Megatron, covering routing, load balancing, expert parallelism, and training-to-serving workflows.
- **[2026/10]** **[Scale Bitwise-Deterministic Pretraining with NVIDIA Megatron Core](https://developer.nvidia.com/blog/scale-bitwise-deterministic-pretraining-with-nvidia-megatron-core/)** - A guide to reproducing training runs, validating checkpoint resume, and reducing determinism overhead at scale with Megatron Core.
- **[2026/08]** **[Megatron Core 0.19](https://github.com/NVIDIA/Megatron-LM/releases/tag/core_v0.19.0)** - Introduces HybridModel, quantile-based MoE router balancing, packed-sequence MoE dispatch, and CUDA Graph-compatible activation offloading.
- **[2026/07]** **[DeepSeek-V3 pretraining on GB300 NVL72](https://developer.nvidia.com/blog/setting-a-world-record-for-moe-pre-training-on-nvidia-gb300-nvl72/)** - Megatron Core achieves 1,648 TFLOPs/s per GPU for DeepSeek-V3 671B on 256 GPUs.
- **[2026/05]** **[DeepSeek-V4 initial support](https://github.com/NVIDIA/Megatron-LM/issues/4468)** - Megatron Core's `dev` branch includes the initial DeepSeek-V4 implementation; Megatron Bridge provides [conversion, inference, and pretraining recipes](https://github.com/NVIDIA-NeMo/Megatron-Bridge/tree/main/examples/models/deepseek_v4).
- **[2026/04]** **[Advancing Emerging Optimizers for Accelerated LLM Training with NVIDIA Megatron](https://developer.nvidia.com/blog/advancing-emerging-optimizers-for-accelerated-llm-training-with-nvidia-megatron/)** - Muon and other emerging optimizers are now supported in Megatron Core via the new **[Emerging-Optimizers](https://github.com/NVIDIA-NeMo/Emerging-Optimizers)** library.

[Previous News](docs/discussions/README.md#previous-news)

# Project Structure

```
Megatron-LM/
├── megatron/
│   ├── core/                    # Megatron Core (kernels, parallelism, building blocks)
│   │   ├── models/              # Transformer, hybrid, and multimodal models
│   │   ├── transformer/         # Transformer building blocks
│   │   ├── tensor_parallel/     # Tensor parallelism
│   │   ├── pipeline_parallel/   # Pipeline parallelism
│   │   ├── context_parallel/    # Context parallelism
│   │   ├── distributed/         # Distributed training (Megatron FSDP, DDP)
│   │   ├── dist_checkpointing/  # Distributed checkpoint saving, loading, and resharding
│   │   ├── optimizer/           # Optimizers
│   │   ├── datasets/            # Dataset loaders
│   │   ├── inference/           # Inference engines and server
│   │   └── export/              # Model export (example: TensorRT-LLM)
│   ├── training/                # Training scripts
│   └── post_training/           # Post-training (quantization, distillation, pruning, etc.)
└── examples/                    # Ready-to-use training examples
```

# Performance Benchmarking

The [NVIDIA Megatron Bridge Performance Summary](https://docs.nvidia.com/nemo/megatron-bridge/latest/performance-summary.html) publishes training throughput, system configurations, parallelism settings, and links to [performance recipes and reproduction instructions](https://github.com/NVIDIA-NeMo/Megatron-Bridge/tree/main/scripts/performance). Use the container and matching code version specified by those instructions when reproducing a result.

Selected results from the **26.08.01 NeMo container** (August 2026):

| Model | System | GPUs | Precision | Sequence length | Tokens/s/GPU | Model TFLOPs/s/GPU |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| DeepSeek-V3 | DGX-GB300 | 256 | MXFP8 | 4,096 | 6,288 | 1,636 |
| DeepSeek-V3 | DGX-GB200 | 256 | MXFP8 | 4,096 | 4,912 | 1,277 |
| Qwen3-235B-A22B | DGX-GB300 | 256 | MXFP8 | 4,096 | 8,832 | 1,306 |
| Nemotron 3 Ultra | DGX-GB300 | 256 | NVFP4 | 8,192 | 3,744 | 1,348 |

See the summary for the full batch sizes and parallelism configurations. MoE benchmarks use force-balanced expert routing and do not drop tokens. These results measure performance under the published benchmark conditions; throughput depends on the model, precision, hardware, and configuration.

# Roadmaps

- **[2026 Q3 Megatron Core Roadmap](https://github.com/NVIDIA/Megatron-LM/issues/5676)**
- **[2026 Q3 MoE Roadmap](https://github.com/NVIDIA/Megatron-LM/issues/6757)** [`dev` branch first developments]
- **[2026 Q3 Megatron FSDP v2 Roadmap](https://github.com/NVIDIA/Megatron-LM/issues/6812)** [experimental]

# Resources

## Getting Help

- 📖 **[Documentation](https://docs.nvidia.com/megatron-core/developer-guide/latest/index.html)** - Official guides and API reference
- 🐛 **[Issues](https://github.com/NVIDIA/Megatron-LM/issues)** - Bug reports and feature requests

## Contributing

Contributions are welcome. Ways to contribute:

- 🐛 **Report bugs** - Help improve reliability
- 💡 **Suggest features** - Shape the future of Megatron Core
- 📝 **Improve docs** - Make Megatron Core more accessible
- 🔧 **Submit PRs** - Contribute code improvements

**→ [Contributing Guide](https://docs.nvidia.com/megatron-core/developer-guide/latest/developer/contribute.html)**

### Check rank-local process group initialization

For a CPU check of NumPy integer strides, run the following from the repository
root in a Megatron test environment (Python 3.12, PyTorch 2.15 CPU, NumPy 2,
pytest, einops and Triton). On a `[16, 16, 2]` grid with `int8` sizes, rank
zero's pipeline group must be `[0, 256]`. This check needs no distributed launch.

```bash
python -m pytest -q tests/unit_tests/test_parallel_state_local_pg_init.py::test_numpy_integer_strides
```

Run from the repository root in a Megatron development environment with eight GPUs.
The check uses Python 3.12, PyTorch 2.14.1 with CUDA 13.0, NCCL 2.30.7,
Transformer Engine 3.0 (development build), pytest, einops and eight B300 GPUs.
Use an unbound NCCL default group and the default initialization barrier setting
to exercise rank-local creation. Model and grid initialization use global
creation on PyTorch before 2.14 or on partial grids. Multi-stage pipelines
and custom embedding callbacks create pipeline and embedding groups in
global order on every rank.

The tests compare ordered membership and run collectives with eight ranks,
including two tensor shards across four pipeline stages, two shared sequence
shards, and a four-rank grid starting at rank four. The 32,768-rank cases
count group creation calls without allocating communicators. The second launch
runs the four-rank GTP cases. Both launches compare a globally initialized
reference against a locally initialized sharded layer. Look for `Local GTP groups:`
in the output to confirm local creation on the supported setup.

```bash
python -m torch.distributed.run --standalone --nproc-per-node=8 -m pytest -q \
  -m 'not flaky_in_dev and not large and not experimental' \
  tests/unit_tests/test_parallel_state_local_pg_init.py \
  tests/unit_tests/test_parallel_state.py tests/unit_tests/test_hyper_comm_grid.py \
  tests/unit_tests/test_gtp_parallel_layout.py \
  tests/unit_tests/generalized_tensor_parallel/test_gtp_cp_overlap.py \
  tests/unit_tests/test_dynamic_process_groups_config.py \
  tests/unit_tests/test_parallel_state_teardown.py \
  tests/unit_tests/test_parallel_state_teardown_resources.py \
  tests/unit_tests/test_parallel_state_teardown_fp8.py &&
python -m torch.distributed.run --standalone --nproc-per-node=4 -m pytest -q \
  tests/unit_tests/generalized_tensor_parallel/test_gtp_cp_overlap.py
```

For a CPU check on PyTorch 2.14 with Gloo, einops and Triton installed, run:

```bash
python -m torch.distributed.run --standalone --nproc-per-node=2 -m pytest -q \
  tests/unit_tests/test_parallel_state_local_pg_init.py::test_partial_group_helpers
```

Both ranks create a hierarchy for rank zero and then sum their ranks over
a new global group. The eight-rank launch also checks a partial dynamic
context parallel group before the global sum.

On PyTorch 2.10 with Gloo and Triton installed, run this CPU check. Rank zero
creates a local singleton before both ranks form a global group and sum
their ranks. Direct `create_group` calls preserve the caller's synchronization
choice. PyTorch 2.14 counts local calls too, so this asymmetric sequence
only applies to older versions.

```bash
python -m torch.distributed.run --standalone --nproc-per-node=2 -m pytest -q \
  tests/unit_tests/test_parallel_state_local_pg_init.py::test_explicit_local_group_before_global_group
```

## Citation

If you use Megatron in your research or project, use the following citation:

```bibtex
@article{megatron-lm,
  title={Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism},
  author={Shoeybi, Mohammad and Patwary, Mostofa and Puri, Raul and LeGresley, Patrick and Casper, Jared and Catanzaro, Bryan},
  journal={arXiv preprint arXiv:1909.08053},
  year={2019}
}
```
