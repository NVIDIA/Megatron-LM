#!/usr/bin/env bash
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

set -euo pipefail

cd "$(dirname "$0")"
export GITHUB_REPOSITORY=NVIDIA/Megatron-LM PR_NUMBER=123
export PR_AUTHOR_ID=42 MEMBERS_TOKEN=test-token TEAM_PAGES='[{"id":42}]'

gh() {
    if [[ "$2" == graphql ]]; then
        cat
    elif [[ "$*" == "api --paginate orgs/NVIDIA/teams/mcore-engineers/members?per_page=100" \
         && "$GH_TOKEN" == "$MEMBERS_TOKEN" ]]; then
        printf '%s\n' "$TEAM_PAGES"
        return "${TEAM_API_STATUS:-0}"
    else
        return 1
    fi
}
export -f gh

pr='{"state":"OPEN","isDraft":false,"baseRefName":"main","headRefOid":"latest","labels":{"nodes":[]},
     "reviews":{"nodes":[]},"timelineItems":{"totalCount":5,"nodes":[]}}'
approved='.reviews.nodes = [{"state":"APPROVED","commit":{"oid":"latest"}}]'
exempt='.labels.nodes = [{"name":"skip-bot-approval"}]'
transition='.timelineItems.nodes = [{"__typename":"ReadyForReviewEvent","id":"RFR_123"}]'
accepted=$'ready\tRFR_123'

check() {
    local action=$1 expected=$2 fixture=$3 actual
    if [[ "$action" == ready_for_review ]]; then
        fixture="$transition | ($fixture)"
    fi
    actual=$(jq -c "($fixture) | {data: {repository: {pullRequest: .}}}" <<< "$pr" |
        PR_ACTION="$action" bash pr_draft_gate.sh)
    if [[ "$actual" != "$expected" ]]; then
        echo "$action $fixture: expected $expected, got $actual" >&2
        exit 1
    fi
}

check opened draft "."
check opened draft "$exempt"
check opened ignore ".isDraft = true"
check opened ignore "$transition"
check ready_for_review draft "."
check ready_for_review "$accepted" "$approved"
check ready_for_review draft "$approved | .headRefOid = \"updated\""
check ready_for_review draft "$approved | .reviews.nodes[0].state = \"DISMISSED\""
check ready_for_review draft "$approved | .reviews.nodes[0].state = \"CHANGES_REQUESTED\""
check ready_for_review "$accepted" "$exempt"
check ready_for_review "$accepted" "., ($exempt)"
check ready_for_review ignore "$exempt | .isDraft = true"
check ready_for_review ignore "$approved | .state = \"CLOSED\""
check ready_for_review ignore "$approved | .baseRefName = \"dev\""
check ready_for_review ready "$approved | .timelineItems.nodes = []"
check ready_for_review ready "$approved | .timelineItems.nodes[0].__typename = \"ConvertToDraftEvent\""
check labeled ignore "$exempt | $transition"
TEAM_PAGES='[{"id":77}]' check ready_for_review "$accepted" "."
TEAM_PAGES='[{"id":77}] [{"id":42}]' check ready_for_review draft "."
TEAM_API_STATUS=1 check ready_for_review "$accepted" "$exempt"
TEAM_API_STATUS=1 check ready_for_review "$accepted" "$approved"
TEAM_API_STATUS=1 check opened draft "."
if jq -c '{data:{repository:{pullRequest:.}}}' <<< "$pr" |
    PR_ACTION=ready_for_review TEAM_PAGES='[]' TEAM_API_STATUS=1 bash pr_draft_gate.sh; then
    echo "A failed team lookup must fail the gate" >&2
    exit 1
fi
echo "Draft gate cases passed."
