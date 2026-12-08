// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

// Run only from the trusted default branch; never load code from a candidate PR.
module.exports = async ({ github, context, core }) => {
  const { owner, repo } = context.repo;
  if (`${owner}/${repo}` !== 'NVIDIA/Megatron-LM') return;

  const runs = await github.paginate(github.rest.actions.listWorkflowRunsForRepo, {
    owner, repo, status: 'waiting', per_page: 100,
  });
  for (const candidate of runs) {
    if (candidate.name !== 'CICD Megatron-LM') continue;
    const match = /^pull-request\/(\d+)$/.exec(candidate.head_branch || '');
    if (!match) continue;
    const pull_number = Number(match[1]);
    const run_id = candidate.id;
    const { data: run } = await github.rest.actions.getWorkflowRun({ owner, repo, run_id });
    if (run.status !== 'waiting' || run.head_branch !== candidate.head_branch ||
        run.name !== 'CICD Megatron-LM' || run.event !== 'push') continue;

    const { data: deployments } = await github.rest.actions.getPendingDeploymentsForRun({
      owner, repo, run_id,
    });
    const environment_ids = deployments
      .filter(d => ['public-ci', 'test'].includes(d.environment.name) && d.current_user_can_approve)
      .map(d => d.environment.id);
    if (!environment_ids.length) continue;

    // Re-read author, labels and head immediately before approving. Fail closed
    // for stale runs, closed PRs, missing metadata, or either missing condition.
    const { data: pr } = await github.rest.pulls.get({ owner, repo, pull_number });
    if (pr.state !== 'open' || pr.user?.login !== 'svcnemo-autobot' ||
        !pr.labels?.some(label => label.name === 'Batch PR') ||
        !pr.head?.sha || pr.head.sha !== run.head_sha) continue;

    await github.rest.actions.reviewPendingDeploymentsForRun({
      owner, repo, run_id, environment_ids, state: 'approved',
      comment: `Approve service-account batch PR #${pull_number} at ${pr.head.sha}.`,
    });
    core.info(`Approved batch PR #${pull_number}, run ${run_id}, head ${pr.head.sha}`);
  }
};
