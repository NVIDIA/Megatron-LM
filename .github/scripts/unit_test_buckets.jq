# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

# Expand one product of a unit-test recipe (tests/test_utils/recipes/*/unit-tests.yaml) into
# its matrix entries: {bucket} per test case, or, for a product with `shards: N` (N > 1),
# {bucket, shard: "K/N"} for K = 1..N. Every shard runs the bucket's tests whose node ids
# tests/unit_tests/shard_selection.py assigns to it, so the N jobs run each test once.
# Usage: jq -L .github/scripts 'include "unit_test_buckets"; [.products[] | unit_test_entries]'
def unit_test_entries:
  (.shards // 1) as $count
  | if ($count | type) != "number" or $count < 1 or $count != ($count | floor) then
      error("unit-test recipe: shards must be a positive integer, got \($count | tojson)")
    else
      .test_case[] as $bucket
      | if $count == 1 then
          {bucket: $bucket}
        else
          range(1; $count + 1) | {bucket: $bucket, shard: "\(.)/\($count)"}
        end
    end;

# Keep the normal matrix (including recipe opt-outs) unless one directory owns the diff.
# Include child buckets because find_test_cases.py excludes them from the parent.
def unit_test_matrix:
  [.products[] | select(.testmon != false) | unit_test_entries]
  + [.products[] | select(.testmon == false) | unit_test_entries + {mode: "testmon-disabled"}]
  | (env.UNIT_TEST_DIR // "") as $dir
  | if $dir == "" then .
    else
      ($dir + "/**/*.py") as $bucket
      | map(select(.bucket | startswith($dir + "/")))
      | if any(.bucket == $bucket) then .
        # Platforms without a dedicated bucket use their normal catch-all launch settings.
        else [{bucket: $bucket, recipe_bucket: "tests/unit_tests/**/*.py"}] + .
        end
    end;
