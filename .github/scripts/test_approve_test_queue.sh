#!/usr/bin/env bash
set -euo pipefail

readonly WORKFLOW=${WORKFLOW:-.github/workflows/cicd-approve-test-queue.yml}
readonly EXTERNAL_QUEUE='          - branch: all'
readonly WORKFLOW_RUN_EVENT='  workflow_run:'
readonly CICD_COMPLETION_TRIGGER='    workflows: ["CICD Megatron-LM"]'
readonly COMPLETED_ACTIVITY='    types: [completed]'
readonly CONCURRENCY_GROUP='  group: approve-test-queue'
readonly SERIALIZED_RUNS='  cancel-in-progress: false'
readonly INTERNAL_SERVICE_ACCOUNT='          INTERNAL_SERVICE_ACCOUNTS = {"svcnemo-autobot"}'
readonly INTERNAL_SERVICE_ACCOUNT_CHECK='              return login in INTERNAL_SERVICE_ACCOUNTS or any('
readonly RUN_ALL_TESTS_VARIABLE='          ALLOW_PR_RUN_ALL_TESTS: ${{ vars.ALLOW_PR_RUN_ALL_TESTS }}'
readonly RUN_ALL_TESTS_LABELS='          RUN_ALL_TESTS_LABELS = FUNCTIONAL_TEST_LABELS | {RUN_TESTS_LABEL}'
readonly RUN_ALL_TESTS_GUARD='              if not auto_approve_batch and not ALLOW_PR_RUN_ALL_TESTS and workflow_labels & RUN_ALL_TESTS_LABELS:'

if [[ $(/usr/bin/grep -c -F "$EXTERNAL_QUEUE" "$WORKFLOW") -ne 1 ]]; then
  echo "Approve Test Queue must define exactly one global external worker" >&2
  exit 1
fi

if /usr/bin/grep -q -F 'contributor_type: [internal, external]' "$WORKFLOW"; then
  echo "Approve Test Queue must not race multiple workers against the global external queue" >&2
  exit 1
fi

if [[ $(/usr/bin/grep -c -F 'if CONTRIBUTOR_TYPE == "external":' "$WORKFLOW") -ne 3 ]]; then
  echo "Approve Test Queue must filter queued, running, and waiting external runs globally" >&2
  exit 1
fi

for expected in \
  "$WORKFLOW_RUN_EVENT" \
  "$CICD_COMPLETION_TRIGGER" \
  "$COMPLETED_ACTIVITY" \
  "$CONCURRENCY_GROUP" \
  "$SERIALIZED_RUNS"; do
  if [[ $(/usr/bin/grep -c -F "$expected" "$WORKFLOW") -ne 1 ]]; then
    echo "Approve Test Queue must wake on completed CICD runs without racing approvals: $expected" >&2
    exit 1
  fi
done

if [[ $(/usr/bin/grep -c -F "$INTERNAL_SERVICE_ACCOUNT" "$WORKFLOW") -ne 1 ]]; then
  echo "Approve Test Queue must classify svcnemo-autobot as internal without relying on the SSO export" >&2
  exit 1
fi

if [[ $(/usr/bin/grep -c -F "$INTERNAL_SERVICE_ACCOUNT_CHECK" "$WORKFLOW") -ne 1 ]]; then
  echo "Approve Test Queue must apply its internal service-account allowlist" >&2
  exit 1
fi

for expected in \
  "$RUN_ALL_TESTS_VARIABLE" \
  "$RUN_ALL_TESTS_LABELS" \
  "$RUN_ALL_TESTS_GUARD"; do
  if [[ $(/usr/bin/grep -c -F "$expected" "$WORKFLOW") -ne 1 ]]; then
    echo "Approve Test Queue must skip PRs requesting all tests when disabled: $expected" >&2
    exit 1
  fi
done

guard_line=$(/usr/bin/grep -n -F "$RUN_ALL_TESTS_GUARD" "$WORKFLOW" | /usr/bin/cut -d: -f1)
next_approval_line=$(/usr/bin/awk -v start="$guard_line" 'NR > start && /print\(f"Approving workflow/ { print NR; exit }' "$WORKFLOW")
if [[ -z "$next_approval_line" ]] || ! /usr/bin/sed -n "${guard_line},${next_approval_line}p" "$WORKFLOW" \
  | /usr/bin/grep -q -F '                  continue'; then
  echo "Approve Test Queue must continue past disabled full-test PRs before approving another workflow" >&2
  exit 1
fi

python3 - "$WORKFLOW" <<'PY'
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

workflow = Path(sys.argv[1]).read_text()
assert 'MAX_CONCURRENCY_DEV: ${{ vars.MAX_CONCURRENCY_DEV }}' in workflow
assert 'MAX_CONCURRENCY_OTHERS: ${{ vars.MAX_CONCURRENCY_OTHERS }}' in workflow
assert 'TARGET_BRANCH: ${{ matrix.branch }}' in workflow
start = workflow.index('          if CONTRIBUTOR_TYPE == "external":')
end = workflow.index('          API_BASE =', start)
limit_code = compile(textwrap.dedent(workflow[start:end]), sys.argv[1], "exec")


def limit(branch, contributor="internal", dev=None, others=None, shared="8"):
    env = {
        "TARGET_BRANCH": branch,
        "MAX_CONCURRENCY": shared,
        "MAX_CONCURRENCY_EXTERNAL": "3",
    }
    for name, value in (("MAX_CONCURRENCY_DEV", dev), ("MAX_CONCURRENCY_OTHERS", others)):
        if value is not None:
            env[name] = value
    namespace = {"os": SimpleNamespace(environ=env), "CONTRIBUTOR_TYPE": contributor}
    exec(limit_code, namespace)
    return namespace["MAX_CONCURRENCY"]


for branch in ("dev", "others"):
    for override, expected in ((None, 4), ("", 4), (" ", 4), ("0", 0), ("1", 1), ("2", 2)):
        assert limit(branch, **{branch: override}) == expected
    assert limit(branch, shared="9") == 4
    for override in ("-1", "invalid", "1.5"):
        try:
            limit(branch, **{branch: override})
        except ValueError:
            pass
        else:
            raise AssertionError(f"Accepted invalid {branch} concurrency: {override!r}")
assert limit("dev", dev="1", others="invalid") == 1
assert limit("others", dev="invalid", others="2") == 2
for override in ("0", "1", "invalid"):
    assert limit("main", dev=override, others=override) == 4
    assert limit("all", contributor="external", dev=override, others=override) == 3
PY

python3 - "$WORKFLOW" <<'PY'
import re
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

workflow = Path(sys.argv[1]).read_text()
start = workflow.index('          # Headers for GitHub API')
end = workflow.index('          # Get current running and queued workflows', start)
helpers_code = compile(textwrap.dedent(workflow[start:end]), sys.argv[1], "exec")
start = workflow.index('          FUNCTIONAL_TEST_LABEL =')
end = workflow.index('          ALLOW_PR_RUN_ALL_TESTS =', start)
labels_code = compile(textwrap.dedent(workflow[start:end]), sys.argv[1], "exec")


class RequestException(Exception):
    def __init__(self, response=None):
        super().__init__("request failed")
        self.response = response


class Response:
    def __init__(self, status, headers=None, body=None):
        self.status_code = status
        self.headers = headers or {}
        self.links = {}
        self.text = ""
        self._body = body

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RequestException(self)


def load(responses):
    """Run the workflow helpers against a scripted sequence of API responses."""
    state = SimpleNamespace(requests=[], sleeps=[], tokens=[])

    def sender(method):
        def send(*args, **kwargs):
            state.requests.append(args[0])
            state.tokens.append((method, kwargs["headers"]["Authorization"]))
            return responses.pop(0)

        return send

    def fail_exit(code=0):
        raise SystemExit(code)

    fake_requests = SimpleNamespace(
        get=sender("GET"),
        post=sender("POST"),
        exceptions=SimpleNamespace(
            ConnectionError=ConnectionError, Timeout=TimeoutError, RequestException=RequestException
        ),
    )
    fake_time = SimpleNamespace(time=lambda: 1000, sleep=state.sleeps.append)
    state.ns = {
        "READ_TOKEN": "read-token",
        "APPROVAL_TOKEN": "approval-token",
        "API_BASE": "https://api.example",
        "INTERNAL_SERVICE_ACCOUNTS": set(),
        "sso_users": {},
        "re": re,
        "requests": fake_requests,
        "time": fake_time,
        "exit": fail_exit,
    }
    exec(labels_code, state.ns)
    exec(helpers_code, state.ns)
    return state


def limited(remaining="0", reset="1009"):
    return Response(403, {"X-RateLimit-Remaining": remaining, "X-RateLimit-Reset": reset})


# Primary rate limit sleeps until the reset, then returns the successful result.
state = load([limited(), Response(200, body={"ok": True})])
assert state.ns["make_request"]("x") == {"ok": True}
assert state.sleeps == [10] and len(state.requests) == 2

# Waiting exactly 60s retries; 61s warns and stops without any further request.
state = load([limited(reset="1059"), Response(200, body={"ok": True})])
assert state.ns["make_request"]("x") == {"ok": True} and state.sleeps == [60]
state = load([limited(reset="1060"), Response(200, body={"ok": True})])
try:
    state.ns["make_request"]("x")
except SystemExit as e:
    assert e.code == 0
else:
    raise AssertionError("Long rate-limit wait must exit successfully")
assert state.sleeps == [] and len(state.requests) == 1

# Ordinary errors are not treated as rate limits.
assert load([Response(403)]).ns["make_request"]("x") is None
assert load([Response(403, {"X-RateLimit-Remaining": "5"})]).ns["make_request"]("x") is None

# 429 honors Retry-After, and keeps exponential backoff when the header is missing.
state = load([Response(429, {"Retry-After": "3"}), Response(200, body={"ok": True})])
assert state.ns["make_request"]("x") == {"ok": True} and state.sleeps == [3]
state = load([Response(429), Response(429), Response(200, body={"ok": True})])
assert state.ns["make_request"]("x") == {"ok": True} and state.sleeps == [1, 2]

# Successful GET/POST results and return_response are preserved.
response = Response(200, body={"ok": True})
assert load([response]).ns["make_request"]("x", return_response=True) is response
assert load([Response(200, body=[1])]).ns["make_request"]("x", method="POST", data={}) == [1]

# Reads use the job token; only the approval POST uses the PAT.
state = load([Response(200, body={}), Response(200, body=[1])])
state.ns["make_request"]("x")
state.ns["make_request"]("x", method="POST", data={})
assert state.tokens == [("GET", "token read-token"), ("POST", "token approval-token")]


def pr(number, base="main", labels=()):
    return Response(
        200,
        body={"base": {"ref": base}, "labels": [{"name": n} for n in labels], "user": {"login": "u"}},
    )


# PR lookups are reused across branch, label, and contributor checks.
state = load([pr(1, labels=("Run tests",)), pr(2, base="dev")])
run_1 = {"head_branch": "pull-request/1"}
run_2 = {"head_branch": "pull-request/2"}
for _ in range(3):
    assert state.ns["get_pr_base_branch"](run_1)[0] == "main"
    assert state.ns["get_pr_labels"](run_1) == {"Run tests"}
    assert state.ns["matches_contributor"](run_1, "external")
assert len(state.requests) == 1
assert state.ns["get_pr_base_branch"](run_2)[0] == "dev"
assert len(state.requests) == 2

for label in ("Run functional tests", "Run Merge-Queue jobs"):
    state = load([pr(1, labels=(label,))])
    assert state.ns["has_functional_test_label"](run_1)
    assert label in state.ns["RUN_ALL_TESTS_LABELS"]
assert not load([pr(1, labels=("Run tests",))]).ns["has_functional_test_label"](run_1)

# A failed lookup is not cached, and non-PR runs make no request.
state = load([Response(404), pr(1)])
assert state.ns["get_pr_base_branch"](run_1) == (None, None)
assert state.ns["get_pr_base_branch"](run_1)[0] == "main"
assert len(state.requests) == 2
assert state.ns["get_pr_base_branch"]({"head_branch": "main"}) == (None, None)
assert len(state.requests) == 2
PY

echo "Approve Test Queue preserves branch-specific concurrency while skipping disabled full-test PRs"

python3 - "$WORKFLOW" <<'PY'
import contextlib
import io
import json
import os
import re
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import mock_open, patch

source = Path(sys.argv[1]).read_text()
source = source.split('      - name: Approve waiting deployments\n', 1)[1]
source = textwrap.dedent(source.split('        run: |\n', 1)[1].split('\n  notify:', 1)[0])


def approvals(prs, queued=(), running=(), waiting=(), branch="main", contributor="internal", limit=20,
              labels=None, allow_full=True, held=(), refetch=None):
    runs = {}
    approved = []
    by_status = {}
    for status, numbers in (("queued", queued), ("in_progress", running), ("waiting", waiting)):
        by_status[status] = []
        for number in numbers:
            run_id = len(runs) + 1
            run = {"id": run_id, "name": "CICD Megatron-LM", "display_title": str(number),
                   "head_branch": f"pull-request/{number}", "created_at": f"2026-01-01T00:00:{run_id:02d}Z"}
            runs[run_id] = number
            by_status[status].append(run)

    def response(data):
        return SimpleNamespace(status_code=200, links={}, json=lambda: data, raise_for_status=lambda: None)

    def get(url, **kwargs):
        assert kwargs["headers"]["Authorization"] == "token read", url
        if "actions/runs?" in url:
            status = re.search(r"status=([^&]+)", url).group(1)
            return response({"workflow_runs": by_status[status]})
        if "/pulls/" in url:
            number = int(url.rsplit("/", 1)[1])
            assert number not in held, f"looked up PR #{number} held at public-ci"
            author, base = prs[number]
            pr_labels = [{"name": label} for label in (labels or {}).get(number, ())]
            return response({"number": number, "user": {"login": author}, "base": {"ref": base}, "labels": pr_labels})
        if url.endswith("/pending_deployments"):
            number = runs[int(url.split("/runs/")[1].split("/")[0])]
            return response((refetch or {}).get(number, [{"id": 1, "environment": {"id": 1, "name": "test"}}]))
        raise AssertionError(url)

    def post(url, **kwargs):
        assert kwargs["headers"]["Authorization"] == "token pat", url
        approved.append(runs[int(url.split("/runs/")[1].split("/")[0])])
        return response([{"state": "approved"}])

    sso = {author: {"org_roles": ["NVIDIA:Member"]} for author, _ in prs.values()} if contributor == "internal" else {}
    env = {"APPROVAL_TOKEN": "pat", "READ_TOKEN": "read", "GITHUB_REPOSITORY": "NVIDIA/Megatron-LM",
           "CONTRIBUTOR_TYPE": contributor, "MAX_CONCURRENCY": str(limit * 2),
           "MAX_CONCURRENCY_EXTERNAL": str(limit), "SSO_USERS_FILE": "sso.json",
           "TARGET_BRANCH": branch,
           "ALLOW_PR_RUN_ALL_TESTS": str(allow_full).lower(),
           "TEST_RUN_IDS": json.dumps([run["id"] for run in by_status["waiting"] if runs[run["id"]] not in held])}
    with patch.dict(os.environ, env), patch.dict(sys.modules, {"requests": SimpleNamespace(get=get, post=post)}), \
         patch("builtins.open", mock_open(read_data=json.dumps(sso))), contextlib.redirect_stdout(io.StringIO()):
        try:
            exec(compile(source.replace("${{ matrix.branch }}", branch), "queue", "exec"), {})
        except SystemExit as exc:
            assert exc.code == 0, exc.code
    return approved


prs = {1: ("alice", "main"), 2: ("alice", "main"), 3: ("alice", "main"),
       4: ("bob", "main"), 5: ("alice", "dev")}
# Existing active work and approvals in this pass both consume the author's slots.
assert approvals(prs, queued=[1], running=[2], waiting=[3, 4]) == [4]
assert approvals(prs, waiting=[1, 2, 3, 4]) == [1, 2, 4]
assert approvals(prs, running=[1], waiting=[2, 3, 4]) == [2, 4]
# A PR appearing in both status snapshots still consumes only one author slot.
assert approvals(prs, queued=[1], running=[1], waiting=[2, 3]) == [2]
# Different branches remain independent, including the global external queue.
assert approvals(prs, running=[1, 2], waiting=[3, 4, 5], contributor="external") == [4, 5]
assert approvals(prs, running=[1, 2], waiting=[5], branch="dev") == [5]
release_prs = {n: (author, "release/a" if base == "main" else "release/b")
               for n, (author, base) in prs.items()}
assert approvals(release_prs, running=[1, 2], waiting=[3, 4, 5], branch="others") == [4, 5]
# The existing queue-wide limit still applies.
assert approvals(prs, waiting=[1, 2, 4], limit=2) == [1, 2]
# Runs held at the public-ci gate are never looked up, approved, or counted.
assert approvals(prs, waiting=[1, 4], held={1}) == [4]
assert approvals(prs, waiting=[1, 4], held={1}, limit=1) == [4]
# A run that left the test queue after the snapshot is skipped without exiting.
for stale in ([], [{"id": 2, "environment": {"id": 2, "name": "public-ci"}}]):
    assert approvals(prs, waiting=[1, 4], refetch={1: stale}, limit=1) == [4]
for label in ("Run functional tests", "Run Merge-Queue jobs"):
    assert approvals(prs, waiting=[1, 4], labels={1: [label], 4: [label]}) == [1]
    assert approvals(prs, waiting=[1, 4], labels={1: [label]}, allow_full=False) == [4]
    for other_label in ("Run functional tests", "Run Merge-Queue jobs"):
        labels = {5: [label], 4: [other_label]}
        assert approvals(prs, queued=[5], waiting=[4], labels=labels) == []
        assert approvals(prs, running=[5], waiting=[4], labels=labels) == []
# Service batches receive actual approvals, but still consume global queue capacity.
batch_prs = {1: ("svcnemo-autobot", "main"), 2: ("svcnemo-autobot", "main"),
             3: ("svcnemo-autobot", "main"), 4: ("alice", "main")}
for label in ("Run functional tests", "Run Merge-Queue jobs"):
    labels = {1: [label], 3: ["Batch PR", label], 4: ["Batch PR", label]}
    assert approvals(batch_prs, running=[1, 2], waiting=[4, 3], labels=labels,
                     limit=3, allow_full=False) == [3]
    # Full and paused queues also block matching batches.
    for limit in (0, 2):
        assert approvals(batch_prs, running=[1, 2], waiting=[3], labels=labels,
                         limit=limit, allow_full=False) == []
    # A successful batch approval fills the final slot and stops the loop.
    assert approvals(batch_prs, waiting=[1, 3], labels={1: ["Batch PR"], 3: ["Batch PR"]},
                     limit=1) == [1]
    # Author alone and label alone do not receive the exception.
    assert approvals(batch_prs, waiting=[1, 4], labels=labels, allow_full=False) == []
    assert approvals(batch_prs, waiting=[3], labels=labels, held={3}) == []
    assert approvals(batch_prs, waiting=[3], labels=labels, refetch={3: []}) == []
print("Approve Test Queue limits each author to two active PRs per base branch")
PY

python3 - "$WORKFLOW" <<'PY'
import contextlib
import io
import json
import os
import sys
import tempfile
import textwrap
import urllib.error
from pathlib import Path
from unittest.mock import patch

step = Path(sys.argv[1]).read_text().split("      - name: List runs pending at the test environment\n", 1)[1]
code = compile(textwrap.dedent(step.split("        run: |\n", 1)[1].split("\n  approve-queue:", 1)[0]), "list", "exec")


class Response(io.BytesIO):
    def __init__(self, data, headers=None):
        super().__init__(json.dumps(data).encode())
        self.headers = headers or {}


def http_error(status, headers=None):
    return urllib.error.HTTPError("https://api.example", status, "error", headers or {}, None)


def list_test_runs(runs, nodes, faults=None):
    """Run the listing against fake REST pages and GraphQL nodes; return (exit code, run_ids, batch sizes, stdout)."""
    faults = {kind: list(items) for kind, items in (faults or {}).items()}
    pages = [runs[i:i + 100] for i in range(0, len(runs), 100)] or [[]]
    batches = []

    def urlopen(request, timeout):
        assert timeout == 30 and request.headers["Authorization"] == "Bearer read"
        kind = "graphql" if request.full_url.endswith("/graphql") else "rest"
        if faults.get(kind):
            fault = faults[kind].pop(0)
            if isinstance(fault, Exception):
                raise fault
            return Response(fault)
        if kind == "rest":
            page = int(request.full_url.rsplit("page=", 1)[1])
            return Response({"workflow_runs": pages[page - 1]},
                            {"Link": '<next>; rel="next"' if page < len(pages) else ""})
        ids = json.loads(request.data)["variables"]["ids"]
        batches.append(len(ids))
        found = [nodes.get(node_id) for node_id in ids]
        errors = [{"type": "NOT_FOUND", "path": ["nodes", i]} for i, node in enumerate(found) if node is None]
        return Response({"data": {"nodes": found}, **({"errors": errors} if errors else {})})

    with tempfile.NamedTemporaryFile("r") as output, patch("urllib.request.urlopen", urlopen), \
         patch("time.sleep"), contextlib.redirect_stdout(io.StringIO()) as stdout, \
         patch.dict(os.environ, {"READ_TOKEN": "read", "GITHUB_REPOSITORY": "NVIDIA/Megatron-LM",
                                 "GITHUB_OUTPUT": output.name}):
        status = None
        try:
            exec(code, {"__name__": "__main__"})
        except SystemExit as exc:
            status = exc.code
        lines = Path(output.name).read_text().splitlines()
    return status, (json.loads(lines[0].split("=", 1)[1]) if lines else None), batches, stdout.getvalue()


def run(run_id, name="CICD Megatron-LM"):
    return {"id": run_id, "node_id": f"WFR_{run_id}", "name": name}


def node(run_id, *environments):
    return {"databaseId": run_id,
            "pendingDeploymentRequests": {"nodes": [{"environment": {"name": e}} for e in environments]}}


# 150 CICD runs over two REST pages: test, public-ci, empty pending list, and NOT_FOUND (finished) nodes.
runs = [run(i) for i in range(1, 151)] + [run(999, "Approve Test Queue")]
nodes = {f"WFR_{i}": node(i, "test") if i % 4 == 0 else node(i, "public-ci") if i % 4 == 1 else node(i)
         for i in range(1, 151) if i % 4 != 3}
expected = [i for i in range(1, 151) if i % 4 == 0]
status, run_ids, batches, _ = list_test_runs(runs, nodes)
assert (status, run_ids, batches) == (0, expected, [100, 50]), (status, run_ids, batches)
assert list_test_runs([], {})[:3] == (0, [], [])

# Transient 5xx and timeouts are retried.
faults = {"rest": [http_error(502), TimeoutError()], "graphql": [http_error(503)]}
assert list_test_runs(runs, nodes, faults)[:2] == (0, expected)

# Rate limits on REST or GraphQL skip this tick with an empty queue and a warning.
for faults in ({"rest": [http_error(403, {"X-RateLimit-Remaining": "0"})]},
               {"rest": [http_error(429)]},
               {"graphql": [http_error(403, {"Retry-After": "30"})]},
               {"graphql": [{"data": None, "errors": [{"type": "RATE_LIMITED"}]}]}):
    status, run_ids, _, stdout = list_test_runs(runs, nodes, faults)
    assert (status, run_ids) == (0, []) and "::warning::" in stdout, faults

# Persistent or non-rate-limit failures fail the job without publishing a queue.
for faults in ({"graphql": [http_error(502)] * 5},
               {"rest": [http_error(404)]},
               {"rest": [http_error(403)]},
               {"graphql": [{"data": None, "errors": [{"type": "FORBIDDEN"}]}]}):
    status, run_ids, _, _ = list_test_runs(runs, nodes, faults)
    assert status not in (0, None) and run_ids is None, faults
print("Approve Test Queue lists only runs pending at the test environment")
PY
