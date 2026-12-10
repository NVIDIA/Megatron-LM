#!/usr/bin/env bash
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

set -euo pipefail

cd "$(dirname "$0")/../.."
export GITHUB_REPOSITORY=NVIDIA/Megatron-LM PR_NUMBER=123
export GUIDE_WRITES
GUIDE_WRITES=$(mktemp)
trap 'rm -f "$GUIDE_WRITES"' EXIT

gh() {
    local issue_path="repos/$GITHUB_REPOSITORY/issues"
    if [[ "$1 $2" == "api graphql" ]]; then
        jq -cn --argjson pr "$PR_SNAPSHOT" '{data:{repository:{pullRequest:$pr}}}'
    elif [[ "$*" == "api --paginate $issue_path/$PR_NUMBER/comments?per_page=100" ]]; then
        printf '%s\n' "$COMMENTS"
    elif [[ "$*" == "api $issue_path/comments/321 --method PATCH -f body="*" --silent" ]]; then
        printf 'patch\n%s\n' "${6#body=}" >> "$GUIDE_WRITES"
    elif [[ "$*" == "pr comment $PR_NUMBER --repo $GITHUB_REPOSITORY --body "* ]]; then
        printf 'create\n%s\n' "$7" >> "$GUIDE_WRITES"
    elif [[ "$*" == "pr comment $PR_NUMBER --repo $GITHUB_REPOSITORY --body-file .github/autobot/draft-review.md" ]]; then
        printf 'explain\n' >> "$GUIDE_WRITES"
    else
        printf 'Unexpected gh call: %s\n' "$*" >&2
        return 1
    fi
}
export -f gh

old_body=$'<!-- megatron-lm-draft-review -->\nOriginal guide.'
marker='<!-- megatron-lm-draft-review-ready: RFR_123 -->'
old_marker='<!-- megatron-lm-draft-review-ready: RFR_122 -->'
approved_body="$old_body"$'\n\n'"$marker"
export PR_SNAPSHOT='{"state":"OPEN","isDraft":false,"baseRefName":"main",
    "timelineItems":{"nodes":[{"__typename":"ReadyForReviewEvent","id":"RFR_123"}]}}'

comment_page() {
    jq -cn --arg user "$1" --arg body "$2" '[{id:321,user:{login:$user},body:$body}]'
}

verify() {
    local expected=$1 actual
    shift
    actual=$(bash .github/scripts/pr_ready_marker.sh verify "$@")
    if [[ "$expected" != "$actual" ]]; then
        printf 'Expected ready event %q, got %q\n' "$expected" "$actual" >&2
        exit 1
    fi
}

export COMMENTS='[]'
verify ""
COMMENTS=$(comment_page contributor "$approved_body") verify ""
COMMENTS=$(comment_page 'github-actions[bot]' "$old_body") verify ""
COMMENTS=$(comment_page 'github-actions[bot]' "$old_body"$'\n\n'"$old_marker") verify ""

export COMMENTS
COMMENTS=$(printf '%s\n%s\n' '[]' "$(comment_page 'github-actions[bot]' "$approved_body")")
verify RFR_123
verify RFR_123 RFR_123
verify "" RFR_122

for change in '.isDraft = true' '.state = "CLOSED"' '.baseRefName = "dev"' \
    '.timelineItems.nodes = []' \
    '.timelineItems.nodes = [{"__typename":"ConvertToDraftEvent"}]' \
    '.timelineItems.nodes[0].id = "RFR_124"'; do
    PR_SNAPSHOT=$(jq -c "$change" <<< "$PR_SNAPSHOT") verify ""
done

bash .github/scripts/pr_ready_marker.sh record RFR_122
bash .github/scripts/pr_ready_marker.sh record RFR_123
bash .github/scripts/pr_ready_marker.sh explain
[[ ! -s "$GUIDE_WRITES" ]]

COMMENTS=$(comment_page 'github-actions[bot]' "$old_body"$'\n\n'"$old_marker") \
    bash .github/scripts/pr_ready_marker.sh record RFR_123
[[ $(cat "$GUIDE_WRITES") == "patch"$'\n'"$approved_body" ]]

: > "$GUIDE_WRITES"
COMMENTS='[]' bash .github/scripts/pr_ready_marker.sh record RFR_123
[[ $(cat "$GUIDE_WRITES") == "create"$'\n'"$(cat .github/autobot/draft-review.md)"$'\n\n'"$marker" ]]

: > "$GUIDE_WRITES"
COMMENTS='[]' bash .github/scripts/pr_ready_marker.sh explain
[[ $(cat "$GUIDE_WRITES") == explain ]]
printf '%s\n' 'Accepted ready-transition cases passed.'
