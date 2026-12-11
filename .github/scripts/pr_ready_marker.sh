#!/usr/bin/env bash
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

set -euo pipefail

guide_file=.github/autobot/draft-review.md
guide_prefix='<!-- megatron-lm-draft-review -->'
ready_prefix='<!-- megatron-lm-draft-review-ready: '

get_guide() {
    gh api --paginate "repos/$GITHUB_REPOSITORY/issues/$PR_NUMBER/comments?per_page=100" |
        jq -cs --arg prefix "$guide_prefix" '
            [.[][] | select(.user.login == "github-actions[bot]" and (.body | startswith($prefix)))]
            | first'
}

get_current_ready_event() {
    # shellcheck disable=SC2016
    gh api graphql -F owner="${GITHUB_REPOSITORY%/*}" -F repo="${GITHUB_REPOSITORY#*/}" \
        -F number="$PR_NUMBER" -f query='
        query($owner: String!, $repo: String!, $number: Int!) {
          repository(owner: $owner, name: $repo) {
            pullRequest(number: $number) {
              state
              isDraft
              baseRefName
              timelineItems(itemTypes: [READY_FOR_REVIEW_EVENT, CONVERT_TO_DRAFT_EVENT], last: 1) {
                nodes { __typename ... on ReadyForReviewEvent { id } }
              }
            }
          }
        }' | jq -er '
            .data.repository.pullRequest as $pr
            | $pr.timelineItems.nodes[0] as $event
            | if $pr == null then error("Missing pull request")
              elif $pr.state == "OPEN" and $pr.isDraft == false and $pr.baseRefName == "main"
                and $event.__typename == "ReadyForReviewEvent" then $event.id
              else "" end'
}

guide=$(get_guide)
case "$1" in
    explain)
        if [[ "$guide" == null ]]; then
            gh pr comment "$PR_NUMBER" --repo "$GITHUB_REPOSITORY" --body-file "$guide_file"
        fi
        ;;
    record)
        accepted_event=${2:?Missing event accepted by the draft gate}
        current_event=$(get_current_ready_event)
        if [[ "$current_event" != "$accepted_event" ]]; then
            exit 0
        fi

        marker="$ready_prefix$accepted_event -->"
        body=$(jq -r --rawfile template "$guide_file" --arg prefix "$ready_prefix" '
            (.body // $template) | split("\n") | map(select(startswith($prefix) | not))
            | join("\n") | sub("\n+$"; "")
        ' <<< "$guide")
        body+=$'\n\n'"$marker"
        if [[ "$guide" == null ]]; then
            gh pr comment "$PR_NUMBER" --repo "$GITHUB_REPOSITORY" --body "$body"
        elif [[ "$body" != "$(jq -r '.body' <<< "$guide")" ]]; then
            comment_id=$(jq -er '.id' <<< "$guide")
            gh api "repos/$GITHUB_REPOSITORY/issues/comments/$comment_id" \
                --method PATCH -f body="$body" --silent
        fi
        ;;
    verify)
        if [[ "$guide" == null ]]; then
            exit 0
        fi

        current_event=$(get_current_ready_event)
        expected_event=${2:-$current_event}
        if [[ -n "$current_event" && "$current_event" == "$expected_event" ]] &&
            jq -e --arg marker "$ready_prefix$current_event -->" \
                '.body | split("\n") | index($marker) != null' <<< "$guide" >/dev/null; then
            printf '%s\n' "$current_event"
        fi
        ;;
    *)
        echo "Unknown draft guide operation: $1" >&2
        exit 1
        ;;
esac
