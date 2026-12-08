// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

const assert = require('node:assert/strict');
const test = require('node:test');
const approve = require('./approve-service-batch-ci.cjs');

async function exercise({ author = 'svcnemo-autobot', labels = ['Batch PR'],
  state = 'open', head = 'current', runHead = 'current', branch = 'pull-request/10262',
  status = 'waiting', event = 'push', name = 'CICD Megatron-LM',
  environments = ['public-ci', 'test', 'production'], canApprove = true,
  repository = 'Megatron-LM', failRead = false } = {}) {
  const writes = [];
  const run = { id: 123, name, head_branch: branch, head_sha: runHead, status, event };
  const actions = {
    listWorkflowRunsForRepo: Symbol('list'),
    getWorkflowRun: async () => ({ data: run }),
    getPendingDeploymentsForRun: async () => ({ data: environments.map((name, id) => ({
      environment: { name, id }, current_user_can_approve: canApprove,
    })) }),
    reviewPendingDeploymentsForRun: async args => { writes.push(args); },
  };
  const github = {
    paginate: async (method, args) => {
      assert.equal(method, actions.listWorkflowRunsForRepo);
      assert.equal(args.status, 'waiting');
      return [run];
    },
    rest: { actions, pulls: { get: async () => {
      if (failRead) throw new Error('API unavailable');
      return { data: { state, user: { login: author }, labels: labels.map(name => ({ name })),
        head: { sha: head } } };
    } } },
  };
  try {
    await approve({ github, context: { repo: { owner: 'NVIDIA', repo: repository } },
      core: { info() {} } });
  } catch (error) {
    assert.equal(writes.length, 0);
    throw error;
  }
  return writes;
}

test('both conditions approve only CI environments on the current head', async () => {
  const [write] = await exercise();
  assert.deepEqual(write.environment_ids, [0, 1]);
  assert.equal(write.state, 'approved');
  assert.equal(write.run_id, 123);
});

test('neither condition alone grants approval', async () => {
  for (const options of [
    { labels: [] }, { author: 'another-user' }, { author: 'another-user', labels: [] },
    { labels: ['batch pr'] }, { author: 'svcnemo-autobot-other' },
  ]) assert.deepEqual(await exercise(options), []);
});

test('stale, closed, non-PR, non-push and unrelated runs are left alone', async () => {
  for (const options of [
    { head: 'new-head' }, { head: null }, { state: 'closed' },
    { branch: 'main' }, { branch: 'pull-request/10262/extra' }, { status: 'completed' },
    { event: 'pull_request' }, { name: 'Other CI' }, { repository: 'another-repo' },
    { environments: ['production'] }, { environments: [] }, { canApprove: false },
  ]) assert.deepEqual(await exercise(options), []);
});

test('API failures cannot grant approval', async () => {
  await assert.rejects(exercise({ failRead: true }), /API unavailable/);
});
