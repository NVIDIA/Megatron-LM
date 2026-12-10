---
name: mbridge-model-support
description: Guide model support in Megatron-LM through phased workflows. Phase 1 covers Bridge model implementation, HF conversion, reference logits, and basic BSHD training. Phases 2 and 3 are planned and not yet defined.
license: Apache-2.0
metadata:
  author: Chen Cui <chcui@nvidia.com>
---

# Bridge model support

Model support is organized into three phases. This skill currently provides
**Phase 1 only**. Phases 2 and 3 will be added later; their scope and acceptance
criteria have not been defined.

| Phase | Scope | Guide / status |
| --- | --- | --- |
| 1 | Bridge and model implementation, HF import/export, reference logits, and basic training verification | [Phase 1 guide](references/phase-1-model-implementation.md) |
| 2 | To be defined | Planned; guidance will be added later |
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
agent creates it when needed, then reuses these same validation scripts.

Report completion by phase. Successful basic training verification completes
Phase 1; it does not establish completion of Phases 2 or 3, production readiness,
full-model convergence, or performance qualification. Do not infer requirements
for the future phases from those limitations.
