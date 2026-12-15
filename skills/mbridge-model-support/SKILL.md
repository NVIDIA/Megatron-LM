---
name: mbridge-model-support
description: Guide model support in Megatron-LM through phased workflows. Phase 1 covers Bridge model implementation, HF conversion, reference logits, and basic BSHD training. Phase 2 covers CP and THD correctness, full-model long-context SFT, and checkpoint resume. Phase 3 is planned and not yet defined.
license: Apache-2.0
metadata:
  author: Chen Cui <chcui@nvidia.com>
---

# Bridge model support

### What belongs in a model-support PR

Under `megatron/bridge/models/<model_name>/`, include only the implementation
files the model needs, plus Python package initializers:

| Path inside the model directory | Purpose |
| --- | --- |
| `<model_name>_bridge.py` | Bridge registration and weight mappings |
| `<model_name>_config.py` | Model configuration |
| `<model_name>_builder.py` | Model-specific construction when the shared builder is insufficient |
| `modeling/` | Model layers and operators |
| `text_only.py` | Optional language-backbone extraction |
| `recipes/<device>/<model_name>.py` | Optional device-specific training recipe. An early, unoptimized recipe may stay outside the PR. |

For an existing family with variants, apply this layout inside the variant
directory. Choose a model name that distinguishes it from other Megatron
features. For example, the Xiaomi LLM uses `xiaomi_mimo` in Python.

Omit a model README. Keep standalone verification and data-preparation code
outside the PR, including proxy generators, router or layer diagnostics, attention
comparisons, and launch scripts. Use a separate validation workspace and record
commands, results, and limitations in the PR description. Keep focused unit and
kernel tests in the repository's test directories and register kernel coverage
where applicable.

**Do not make model-specific changes anywhere under `examples/bridge`, including
inside existing files or directories.** Use its shared launchers as callers.

**Changes to `megatron/core` are strongly discouraged.** Keep model-specific work
in Bridge. Even when a shared need is demonstrated, explain why it warrants a
Core change and obtain the user's explicit approval for the proposed change
before editing any file under `megatron/core`.

Model support is organized into three phases. This skill currently provides
**Phase 1 and Phase 2**. Phase 3 will be added later; its scope and acceptance
criteria have not been defined.

| Phase | Scope | Guide / status |
| --- | --- | --- |
| 1 | Bridge and model implementation, HF import/export, reference logits, and basic training verification | [Phase 1 guide](references/phase-1-model-implementation.md) |
| 2 | CP and THD correctness, real-data 128k SFT, and checkpoint resume | [Phase 2 guide](references/phase-2-training-verification.md) |
| 3 | To be defined | Planned; guidance will be added later |

For initial model support, read the Phase 1 guide and follow its four steps.
Architecture/parallelism feasibility, proxy validation, and numerical diagnosis
support those steps and are also part of Phase 1. The Phase 1 guide links to
additional numerical checks when needed.

Use the bundled scripts for Phase 1 steps 3 and 4:

- [validate_logits.py](scripts/validate_logits.py): capture HF and distributed
  Megatron logits, then compare with the 1% default gate.
- [verify_training.py](scripts/verify_training.py): launch a native model recipe
  and check basic training results.

[Launch commands and supported inputs](references/running-validation.md) use
existing real checkpoints. Proxy generation is model-specific: the implementing
agent creates it in the validation workspace, then reuses these scripts.

For Phase 2, use [verify_layouts.py](scripts/verify_layouts.py) for CP/THD
captures and [verify_resume.py](scripts/verify_resume.py) for native training and
resume records. See [Phase 2 commands](references/running-training-verification.md)
for their contracts and limitations.

Report completion by phase. Successful basic training verification completes
Phase 1; it does not establish completion of Phases 2 or 3, production readiness,
full-model convergence, or performance qualification. Proceed to the Phase 2
guide for customer-workload training verification; use 128k THD SFT by default
when no customer workload is specified. Phase 3 remains undefined.
