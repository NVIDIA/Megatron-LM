# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

# Expand one product of a unit-test recipe (tests/test_utils/recipes/*/unit-tests.yaml) into
# its matrix entries: {bucket} per test case (one per file list for CPU products), or,
# for a product with `shards: N` (N > 1),
# {bucket, shard: "K/N"} for K = 1..N. Every shard runs the bucket's tests whose node ids
# tests/unit_tests/shard_selection.py assigns to it, so the N jobs run each test once.
# Usage: jq -L .github/scripts 'include "unit_test_buckets"; [.products[] | unit_test_entries]'
def unit_test_entries:
  # Recipes may request CPU execution. Runner labels stay in the trusted workflow.
  (if .runner == "cpu" then {runner: "cpu"}
   elif .runner == null then {}
   else error("unit-test recipe: runner must be cpu or omitted") end) as $routing
  | (.shards // 1) as $count
  | if ($count | type) != "number" or $count < 1 or $count != ($count | floor) then
      error("unit-test recipe: shards must be a positive integer, got \($count | tojson)")
    else
      # A CPU product runs its files together. Keep every path in the bucket
      # identity so changing the list also changes the Testmon cache key.
      (if .runner == "cpu" then
         .test_case
         | if length == 0 or any(.[]; contains(",")) or
              (length > 1 and ((unique | length) != length or any(.[]; test("[*?]")))) then
             error("unit-test recipe: a CPU file list requires distinct literal paths without commas")
           else join(",") end
       else .test_case[] end) as $bucket
      | if $count == 1 then
          {bucket: $bucket}
        else
          range(1; $count + 1) | {bucket: $bucket, shard: "\(.)/\($count)"}
        end
    end
  | . + $routing;

# Keep the whole matrix unless one directory owns the diff ($UNIT_TEST_DIR).
# Include child buckets because find_test_cases.py excludes them from the parent.
def unit_test_scope:
  (env.UNIT_TEST_DIR // "") as $dir
  | if $dir == "" then .
    else
      ($dir + "/**/*.py") as $bucket
      # $UNIT_TEST_EXTRA_DIRS (a JSON list) names tests elsewhere that depend on the changed sources.
      | ([$dir] + (env.UNIT_TEST_EXTRA_DIRS | fromjson? // [])) as $dirs
      | map(select(any(.bucket | split(",")[] | startswith($dirs[] + "/"); .)))
      | if any(.bucket == $bucket) then .
        # Platforms without a dedicated bucket use their normal catch-all launch settings.
        else [{bucket: $bucket, recipe_bucket: "tests/unit_tests/**/*.py"}] + .
        end
    end;
