#!/usr/bin/env bash
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

set -euo pipefail

# shellcheck disable=SC2016
gate_result=$(gh api graphql --paginate -F owner="${GITHUB_REPOSITORY%/*}" -F repo="${GITHUB_REPOSITORY#*/}" \
    -F number="$PR_NUMBER" -f query='
    query($owner: String!, $repo: String!, $number: Int!, $endCursor: String) {
      repository(owner: $owner, name: $repo) {
        pullRequest(number: $number) {
          state
          isDraft
          baseRefName
          headRefOid
          labels(first: 100, after: $endCursor) {
            nodes { name }
            pageInfo { hasNextPage endCursor }
          }
          reviews(author: "svcnvidia-nemo-ci", states: [APPROVED, CHANGES_REQUESTED, DISMISSED], last: 1) {
            nodes { state commit { oid } }
          }
          timelineItems(itemTypes: [READY_FOR_REVIEW_EVENT, CONVERT_TO_DRAFT_EVENT], last: 1) {
            nodes { __typename ... on ReadyForReviewEvent { id } }
          }
        }
      }
    }' | jq -ser --arg action "$PR_ACTION" '
    map(.data.repository.pullRequest) as $pages
    | $pages[-1] as $pr
    | $pr.reviews.nodes[0] as $review
    | $pr.timelineItems.nodes[0] as $transition
    | (if $pr == null then error("Missing pull request")
      elif $pr.state != "OPEN" or $pr.isDraft != false or $pr.baseRefName != "main" then "ignore"
      elif $action == "opened" then
        if ($pr.timelineItems.nodes | length) == 0 then "draft" else "ignore" end
      elif $action != "ready_for_review" then "ignore"
      elif any($pages[].labels.nodes[]; .name == "skip-bot-approval") then "ready"
      elif $review.state == "APPROVED" and $review.commit.oid == $pr.headRefOid then "ready"
      else "draft" end) as $decision
    | [$decision, (if $transition.__typename == "ReadyForReviewEvent" then $transition.id // ""
                   else "" end)] | @tsv')

IFS=$'\t' read -r decision ready_event_id <<< "$gate_result"
if [[ "$PR_ACTION" == ready_for_review && "$decision" == draft ]]; then
    team_pages=$(GH_TOKEN="${MEMBERS_TOKEN:?}" gh api --paginate \
        "orgs/${GITHUB_REPOSITORY%/*}/teams/mcore-engineers/members?per_page=100")
    decision=$(jq -ser --argjson author_id "${PR_AUTHOR_ID:?}" '
        if length == 0 or any(.[]; type != "array") then error("Missing team membership data")
        elif any(.[][]; .id == $author_id) then "draft"
        else "ready" end' <<< "$team_pages")
fi

if [[ "$decision" == ready && -n "$ready_event_id" ]]; then
    printf '%s\t%s\n' "$decision" "$ready_event_id"
else
    printf '%s\n' "$decision"
fi
