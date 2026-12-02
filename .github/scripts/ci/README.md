# Multi-platform CI

`ci.yml` runs lint, selects platforms, executes their pipelines, and reports the
required `CI Complete` gate. PRs target `main` or `devops`. Common pre-commit and
helper checks run once before the platform matrix, including requested tests.
All manual platform entrypoints reuse `_platform_pipeline.yml`, preserving image
and test-scope inputs. Every entrypoint runs common checks once before invoking
the platform pipeline; platform workflows contain no duplicate lint job. The shared test gate reports the platform result.

## Platform selection

- `paths_watch` accepts exact files and directory prefixes ending in `/`.
- Vendor-only changes run the affected platforms; shared or unclassified paths
  select all platforms, and the unit plan then blocks unknown paths until they
  are onboarded.
- Documentation (`docs/`, `.md`, `.rst`) skips hardware tests but still reports
  the gate. Documentation-only PRs never start hardware jobs, even when a
  `platform:<name>` label is present.
- Missing diffs/watch rules select all platforms; invalid configs fail. Platform
  selection and unit-group selection are separate: a full platform matrix does
  not imply the diagnostic `selection=all` catalog scope.
- Renames include both old and new paths. Push and scheduled nightly runs use
  the configured execution matrix; manual dispatch and `/ci run` requests use
  the requested platform matrix.
- Labels `platform:<config-name>` override path routing, matching TE, but only
  for PRs that contain at least one code change. Multiple labels take their
  union; `platform:all` selects every platform. Removing all platform labels
  restores automatic routing. Narrow shared-code changes after review.
- A functional case shared by several platforms must appear in all their watch lists.

## Unit group routing

`.flagcicd/project.yaml` is the repository-facing FlagCICD contract. It defines
the PR/branch/nightly/manual stages, L1/L2 required-group policies, coverage
boundary, and logical groups. The planner and both validators read this file
directly and build the logical group index in memory; no generated routing YAML
is required. Edit the project contract and validate it:

```sh
python .github/scripts/ci/validate_flagcicd_contract.py
python .github/scripts/ci/validate_unit_group_catalog.py
```

The logical catalog defines logical groups, their source and test paths,
dependencies, and the groups required by each level. It is the only place that
declares scope, in two separate fields: `paths` trigger a group (implementation
code) and `test_targets` are what the group runs (test code). A platform config
lists no groups at all — every group runs on every platform unless the platform
lists the group's whole `test_targets` in `ignored_tests`, so onboarding a group
is deleting its ignore entries in one platform file. Each execution group runs
the union of its logical groups' `test_targets`, minus the logical groups the
platform opted out of, in catalog order. A group may set an `execution_group`
alias (for example, `plugin` executes as `core`); the alias must target an
existing catalog group, and opting out of the target also stops the alias.
Plugin framework tests live in `tests/unit_tests/plugin/framework/` and execute
through the `plugin -> core` alias. DSA tests live in the sibling `dsa_kernel/`
directory and retain their separate group and platform ignores. A broad ignore
of `tests/unit_tests/plugin/` would cover both scopes, so use the specific
subdirectory for platform exclusions.
`resolve_unit_groups.py` turns the contract into the pytest paths passed to
`run_unit_groups.py`. The validator fails when a tracked path matches more than
one logical group, when a group mixes test code into `paths` or implementation
code into `test_targets`, and when a required group is fully ignored on a
platform. `generate_test_plan.py` combines the catalog with the platform router
and each selected platform's config, writes `unit-test-plan.json` and an Actions
summary, and emits the per-platform execution matrix consumed by `ci.yml`.

The plan is the routing gate for pull requests and the completeness gate for
nightly. PRs use `selection=affected` and select from the diff. Scheduled runs
use `selection=configured`: every logical group each enabled platform can
execute, with the diff ignored. `selection=all` remains a diagnostic scope over
the entire logical catalog. The plan also records `scope`
(`affected_matrix`, `configured_matrix`, or `all_catalog`), `direct_groups`
(logical groups matched directly by a changed path), `direct_gaps` (direct groups
no selected platform actually executes), `fallback_excluded` (an empty field
retained for schema-v1 compatibility), and a `plan_status` of `ready`, `partial`,
or `blocked`:

- `ready`: the selected execution scope is complete and no required group is
  missing. For nightly this includes every configured execution group; an
  affected PR can select a smaller scope.
- `partial`: the plan executes, but it relied on a shared/fallback selection, a
  non-required unresolved group, or a fallback-excluded group. A group fully
  ignored on a platform is an intentional opt-out and does not by itself make
  the plan partial.
- `blocked`: no unit matrix is emitted and `generate-matrix` fails.

`catalog_completeness` and `not_onboarded_groups` are separate from
`plan_status`. The logical catalog is `partial` while any group is fully
ignored on every platform; those groups are not part of the configured matrix
and do not block nightly. The Summary reports `Configured matrix:
complete|incomplete`, `Logical catalog completeness: full|partial`, and the
not-onboarded groups separately.

The project gate policy is stage-specific. The PR stage accepts `ready` and
`partial` plans because a known shared path intentionally expands to the full
executable matrix. Every directly affected group needs an executor on at least
one selected platform, including groups currently ignored everywhere. Without
one the plan is `blocked`: no hardware matrix is emitted, and running unrelated
groups cannot satisfy the missing coverage. Unknown paths, route conflicts,
and required gaps also block the plan. Branch, nightly, and manual
stages currently require `ready`.
The `/ci run` and manual requested entrypoint uses the same planner and the same
evidence gate; its report job downloads the requested plan and platform
attestations before updating the supplemental check.

The contract currently enables the PR (`L1`), branch (`L2`), nightly (`L2`),
and manual (`L2`) stages. L1/L2 select required groups; they are not independent
single-device/distributed acceptance pipelines. Both use the platform's actual
`nproc_per_node`. L0/L3/L4 and release acceptance are future design work, not
runtime configuration. Add them only with executable adapters and gate evidence.

Groups not onboarded on any platform (their whole `test_targets` ignored by
every platform) are reported as `not_onboarded_groups`. This catalog inventory
does not block configured/nightly runs or changes to other groups. A change
that directly matches one blocks until at least one selected platform can run
it. Platform ignores never expand selection; shared infrastructure still
selects the full executable matrix through the normal shared-path routing.
Onboarding is a three-step platform-file action, and the steps must stay in
sync: delete the group's ignore entries on every platform that will run it,
delete the group's source paths from `coverage.omit` in
`.flagcicd/project.yaml` so the sources re-enter the reported coverage
denominator, and run both validators. `coverage.omit` is global: removing an
entry changes every platform's denominator, so a single-platform onboarding
needs a denominator policy first (onboard all reporting platforms together,
or extend the per-platform omit mechanism, which currently only accepts
vendor plugin directories). The current whole-directory
`[not onboarded - transition: ...]` entries are a migration measure; the
architecture evolution plan splits those groups into fine-grained subgroups
before they come back.

Blocking conditions:

- A directly affected group has no execution coverage on any selected platform,
  including when every platform ignores it. Re-enable the affected scope on a
  selected platform before retrying; other groups are not a coverage substitute.
- A changed path is unknown or matches more than one logical group (route
  conflict). Unknown paths still produce a diagnostic full fallback plan, but
  the plan is `blocked` and the fallback is not executed until catalog
  onboarding is completed.
- A missing required group, a required group that is fully ignored on a
  platform, or a platform with no executable groups.
- A shared path falls back to every logical group and executes every group the
  platform can run. This is allowed but marked `partial`.

Every changed path is classified before expansion. A shared path cannot hide an
unknown path, route conflict, or directly affected execution gap in the same
diff. Selection and plan hashes are independent of input path order.
`global.impact_paths` separates shared runtime impact from path ownership:
changes to `megatron/core/*.py` retain their logical owner and expand to all
onboarded groups on selected platforms. Test-runner and functional-test paths are
known shared unit-test infrastructure; platform watch rules still determine
which platforms run their functional cases.

A group not onboarded anywhere that is selected by `all` or shared-path fallback
is recorded in `ignored` and is not executed. This does not itself add unrelated
groups. Direct gaps remain blocking even when the same PR also changes shared
infrastructure. The execution gate independently checks direct-group coverage,
so a `partial` label cannot waive a missing executor.

Plan identity is carried end to end: `ci.yml` exports `plan_hash` and
`expected_unit_groups`, `_platform_pipeline.yml` and `all_tests_common.yml`
forward them, and `run_unit_groups.py` writes them to
`coverage-report/unit-results.json` together with `executed_groups`,
`missing_groups`, `unexpected_groups`, and `status`. The per-platform workflow
verifies this attestation. The final `ci-complete` evidence check is implemented
once in `flagcicd_gate.py`; it recomputes the uploaded plan hash and checks the
schema, stage policy, materialized workflow matrix, and confirms that every `(platform,
device)` in the matrix reports the same `plan_hash`, executes exactly its expected groups, and
has `status=passed`. Each group must also have a zero exit code and valid JUnit
counts from every configured rank and phase. At least one test must pass across
the group; an individual experimental phase may be empty. Missing, corrupt,
inconsistent, failed, or entirely skipped evidence fails the group and final
gate. Existing checkpoints without this evidence are rerun.

For requested tests, control scripts and gate policy are pinned to the workflow
commit (`github.sha`), while catalog and platform configuration come from the
requested source SHA in a separate checkout. Candidate scripts are not executed
by the planner. The plan records `control_sha`, `source_sha`, and per-platform
`config_identity` (source SHA and project/platform file digests). The executor
checks those values before reading its configuration, preventing a plan built
from old default-branch configuration from silently omitting new PR groups.

Managed DooD runner infrastructure guarantees one CI job per physical machine.
Platform/device jobs may run on different machines; unit groups within each job
run sequentially. Device capacity is checked by platform setup. The unit runner
enforces a 3600-second timeout per attempt. Resource locks and group scheduling
are not repository features, and the catalog has no advisory scheduling knobs.
Keep this infrastructure guarantee when changing runner deployment; multiple
runner instances on one host must not share devices concurrently.

Coverage sources in the catalog (`megatron/plugin/`, `megatron/core/`) are the
unit coverage boundary; this is core/plugin coverage, not full Megatron
unit-group coverage. The validator rejects changes to this boundary until the
shell and Python collectors support them; it is not an arbitrary collector
configuration interface. Artifact names such as `coverage-<platform>-<device>` are
transport labels and make no claim about logical-group completeness.
`validate_unit_group_catalog.py` checks path existence against the git index,
dependency acyclicity, platform group names, alias targets, fully ignored
groups, required-group execution through aliases, tracked-path
overlaps between logical groups, and coverage of every `tests/unit_tests/`
directory.

## Prepared wheels

Preparation uploads a platform/attempt-specific wheel artifact, even on a cache
hit. Consumers download that exact artifact from the same run; missing artifacts
fail the job. Test interfaces require a nonempty artifact name, with no separate
preparation switch. Only preparation uses the cross-run cache; consumers have no cache
fallback or local backup. Cache-save failure cannot block artifact delivery.

## Retry policy

Platform configs explicitly enable `test_retry: {transient_retries: 1}`. Omission
means zero retries. Unit groups and functional cases can override the policy with
`transient_retries: 0` or `1`; `n_repeat` remains training repetitions.

The shared runner `.github/scripts/run_unit_groups.py` retries recognized network
failures once, with complete pytest JUnit reports confirming network failures.
Each unit rank/phase has a separate report; functional validations are numbered.
Missing, malformed, or incomplete reports disable automatic retries. Assertions,
golden/loss mismatches, invalid imports/configuration,
OOM, timeout and cancellation are not retried. The unit dataset downloader retries
network failures and HTTP 502/503/504 once, including interrupted streams, with
partial archives replaced and bounded connection/read timeouts. HTTP 404 and
extraction failures are not retried. Setup yq downloads allow two attempts.
Failed coverage/training diagnostics are archived before retrying; checkpoint
directories and model weight files are discarded instead of uploaded.
Artifacts `unit-retry-*` / `functional-retry-*`
retain attempts; summaries distinguish `PASS`, `FLAKY_PASS`, and `FAIL`.
Successful unit groups remain reusable when rerunning failed jobs.
Each attempt allows 60 minutes; functional steps allow 125 minutes for two attempts.

## Comment commands

`ci-requested.yml` handles both PR comments and manual requests:

```text
/ci run ascend
/ci run cuda,ascend
/test ascend
/ci run all
/ci rerun failed
```

Only repository writers/maintainers/admins can request tests on open PRs targeting
`main` or `devops`. Exact commands are required; comment text is never shell code.
The control/report jobs run default-branch code. Test jobs run the exact PR head
SHA, including fork PRs, with read-only permissions and no inherited secrets.
Requested tests publish a separate `CI Requested Tests` check on that SHA; they
never replace `CI Complete`. Old results cannot pass a newer commit.
`/ci rerun failed` restarts only the latest failed automatic CI run for the current
PR commit, preserving the original gate and successful unit-group checkpoints.

Comment handling activates only after these files reach the default branch.
Platforms accept commas/spaces and are sorted/deduplicated, matching TE.
Identical PR/SHA/platform-set requests reuse the running check. Validation is
serialized per PR, and platform execution is serialized per PR/SHA/platform.
Both locks use `queue: max` so distinct pending requests are not replaced.
Normal cancellation completes the check. A force-cancelled reporter may leave a
check pending; the next identical request closes that stale check before starting.
Do not make `CI Requested Tests` a required merge check.

## Coverage reports

Unit coverage (`megatron/plugin/*`, `megatron/core/*`) is combined into
`coverage-report/coverage-<platform>-<device>-all.json` and uploaded as a GitHub
artifact and to FlagCICD via `flagos-ai/FlagOps/actions/post-pytest-report@v2`.

Functional training tests retain their existing execution, retry logs and test
artifacts. Performance smoke report generation and upload are not included.

Configure `FLAGCICD_API_TOKEN` and runner access to
`https://flagcicd.flagos.net/flagcicd/api/v1/cicd/metrics/`. Automatic/manual entrypoints
forward this named secret through the reusable workflows. Fork PRs and requested
tests (`/ci run`) receive no token and retain GitHub artifacts. Backend upload
is skipped with a notice when the token or combined report is missing, and is
limited to two minutes otherwise. A failed test may still upload its report if
one was generated. Upload failures never override test results. Verify live upload
and backend parsing in a repository CI run with the token configured.

## Validation

```sh
python -m pip install PyYAML==6.0.3 coverage==7.6.1 pytest==8.3.5 requests==2.32.5 click==8.1.8
python .github/scripts/ci/validate_flagcicd_contract.py
python .github/scripts/ci/validate_unit_group_catalog.py
python -m unittest discover -s .github/scripts/ci -p 'test_*.py'
python -m unittest discover -s .github/scripts/tests -p 'test_*.py'
```

Before requiring `CI Complete`, verify real Actions runs for docs-only, vendor-only,
mixed/shared changes, failure, cancellation, label changes and comment commands.
Use a test base already containing this CI; the PR introducing these CI files
selects all platforms. Include a fork PR, an unauthorized comment, a push during
requested tests, and a transient failure followed by success. Intentional failures
belong in disposable branches. Local tests do not prove hardware/Actions behavior.
