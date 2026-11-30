# Trigger Internal CI

:warning: This is only useful to NVIDIANs.

Pushes the current branch to the internal GitLab remote and triggers a CI
pipeline — without touching the GitLab UI.

## Prerequisites

**1. Add the internal GitLab as a git remote** (skip if you already have one configured):

```bash
git remote add gitlab git@<gitlab-hostname>:ADLR/Megatron-LM.git
```

To check existing remotes: `git remote -v`

**The name of the origin will be required later!**

**2. Obtain a personal access token:**

1. Open your internal GitLab profile: **User menu → Edit profile → Access tokens**.
2. Click **Add new token**, give it a description, set an expiry, and select the **`api`** scope.
3. Click **Create personal access token** and copy the generated token (starts with `glpat-`).
4. Store it in your environment to avoid passing it on every invocation:

```bash
export GITLAB_TOKEN=glpat-<your-token>
```

**Tip: Store this in your .env or .bashrc file**

## Usage

```bash
python -m pip install python-gitlab
python tools/trigger_internal_ci.py \
  --gitlab-origin gitlab \
  [--access-token glpat-<your-token>] \
  [--functional-test-scope mr] \
  [--functional-test-repeat 5] \
  [--functional-test-cases all] \
  [--functional-test-name release-testing/mcore-vX.Y.Z] \
  [--functional-test-time-limit 14400] \
  [--cluster-gb300 dgxgb300_oci-jhb] \
  [--dry-run]
```

| Argument | Default | Description |
|---|---|---|
| `--gitlab-origin` | *(required)* | Git remote name for the internal GitLab |
| `--access-token` | `$GITLAB_TOKEN` | Personal access token with `api` scope |
| `--functional-test-scope` | `mr` | `FUNCTIONAL_TEST_SCOPE` pipeline variable |
| `--functional-test-repeat` | `5` | `FUNCTIONAL_TEST_REPEAT` pipeline variable |
| `--functional-test-cases` | `all` | `FUNCTIONAL_TEST_CASES` pipeline variable |
| `--functional-test-name` | commit SHA | `FUNCTIONAL_TEST_NAME` pipeline variable — names the run for `pre-release`/`release` scopes (used as the run name and W&B experiment). |
| `--functional-test-time-limit` | *(scope-dependent)* | `FUNCTIONAL_TEST_TIME_LIMIT` pipeline variable, in seconds. Defaults to `14400` (4h) for the long-running `release` and `weekly` scopes; left unset otherwise. |
| `--cluster-gb300` | *(pipeline default)* | `CLUSTER_GB300` pipeline variable (override the default cluster). Functional MR (`mr`, `mr-slim`) and nightly pipelines run the corresponding GB200 matrix on `dgxgb300_oci-jhb` by default. |
| `--dry-run` | off | Print what would happen without pushing or triggering |

> For release testing, set `--functional-test-scope release` and name the run
> with the convention `release-testing/mcore-v<X.Y.Z>` (e.g.
> `release-testing/mcore-v0.17.0`).
>
> On `dev`, pass the release test cases explicitly with
> `--functional-test-cases` (comma-separated, exact `test_case` names) instead
> of `all`. The BERT and T5 functional tests were removed from `dev`, so the
> `bert_release` and `t5_release` jobs that `all` still selects fail on their
> missing configs.

## Example

```bash
# Dry run — no push, no trigger
python tools/trigger_internal_ci.py --gitlab-origin gitlab --dry-run

# Run nightly, including the full GB300 matrix; preview the destination first
python tools/trigger_internal_ci.py \
  --gitlab-origin gitlab \
  --functional-test-scope nightly \
  --cluster-gb300 dgxgb300_oci-jhb \
  --dry-run

# Real run — uses token from environment
python tools/trigger_internal_ci.py --gitlab-origin gitlab

# Release testing — named run on the release scope
python tools/trigger_internal_ci.py \
  --gitlab-origin gitlab \
  --functional-test-scope release \
  --functional-test-name release-testing/mcore-v0.17.0
```

GB300 MR and nightly jobs have a 24-hour GitLab timeout. Their child pipeline runs
asynchronously through an allow-failure trigger, so GB300 does not delay or fail
the parent pipeline. Individual test failures remain visible in the child pipeline.
Existing per-workload Slurm limits are retained within that timeout. GB300 uses the
same `mr` or `mr-slim` test set as GB200 when functional tests are enabled; ordinary
MRs with functional tests disabled remain unchanged.

## Expected behavior

```
Current branch: my-feature-branch
Everything up-to-date
Triggering pipeline on https://<gitlab-hostname> project 19378 @ pull-request/my-feature-branch
Pipeline triggered: https://<gitlab-hostname>/<namespace>/<project>/-/pipelines/123456
```

1. The current branch is detected from git.
2. The branch is force-pushed to the GitLab remote as `pull-request/<branch>`.
3. A pipeline is triggered on that ref with the configured test variables.
4. The URL of the newly created pipeline is printed.
