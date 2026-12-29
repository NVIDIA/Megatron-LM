<!--
Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/88c69034ade976b6fa21e9851c4d56b1274cb2ee/docker/common/README.md
Source license: Apache-2.0.
-->
# NeMo Framework container source ownership

The installed `megatron.bridge` conversion package belongs to `megatron-core`
from the selected GitHub NVIDIA/Megatron-LM revision at `/opt/Megatron-LM`.
`/opt/Megatron-Bridge` is the separately pinned standalone scripts checkout.
Do not install its project, run its `uv sync` or add its `src` to `PYTHONPATH`.
Its training and diffusion APIs are not provided by MLM's conversion package.

The final image also contains `/opt/NeMo` and `/opt/Run`. Their revisions and
the complete MCore SHA are recorded by
`/opt/NeMo-FW/print_sha.sh`. The existing repository-status JSON remains a list;
a sibling `*.bridge_source.json` report records observed package provenance.
The repository-status report is written before source verification. If verification
fails, the repository rows remain available and the script returns the verifier
error. Those rows do not establish the imported Bridge source.

After any environment or source modification, run the verifier in the same
interpreter and environment as the conversion process:

```bash
/opt/venv/bin/python /opt/NeMo-FW/bridge_source.py --output bridge_source.json
```

The check fails if the resolved SHA, tracked files, editable distribution,
namespace or actual AutoBridge import changes. Record its fresh output with
each nightly and release conversion run. An image's build report is not evidence
of the source imported by a later run.

The Framework manifest at `/opt/NeMo-FW/pyproject.toml` identifies the local MLM
source. Dependency sync must use `--inexact --no-install-package megatron-core
--no-install-package megatron-bridge` to preserve the preinstalled provider.
Do not bypass a failed source check by reinstalling another revision.

The final assembly excludes Export-Deploy, Evaluator and `nvidia-lm-eval`.
Build the base with `VLLM_WHEEL_SRC=vllm_wheel_none` when these consumers are
not needed. Ray supports Python workloads; Java workers and Python-to-Java
cross-language calls are unsupported because its optional Java archive is removed.
