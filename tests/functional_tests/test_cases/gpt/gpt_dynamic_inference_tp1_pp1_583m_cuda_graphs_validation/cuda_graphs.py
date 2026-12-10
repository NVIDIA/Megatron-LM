# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.

import argparse
import json
import math
import os
import shutil
import subprocess
import time

OUTPUT_DIR = "/tmp/dyn-inf-cuda-graph-test"
NUM_CUDA_GRAPHS_LIST = [0, 1, 4, 8, 16]
INCOMING_REQUESTS_PER_STEP = 8
LOGPROB_ABS_TOL = 1e-3  # same abs tolerance as test_inference_regular_pipeline.py
NUM_TRIALS = 1  # use >1 if re-adding latency validation


def clear_output_dir() -> None:
    """Clear output directory."""
    shutil.rmtree(OUTPUT_DIR, ignore_errors=True)
    os.mkdir(OUTPUT_DIR)


def get_output_path(num_cuda_graphs: int, trial_idx: int) -> str:
    """Get output path for a given test.

    Args:
        num_cuda_graphs (int): Number of cuda graphs used.
        trial_idx (int): Trial index, for when running multiple trials per test.

    Return:
        (str) Test output path.
    """
    return os.path.join(OUTPUT_DIR, f"n{num_cuda_graphs}_t{trial_idx}.json")


def run_tests(args: argparse.Namespace) -> None:
    """Run all tests, iterating over `num_cuda_graphs` and `NUM_TRIALS`."""

    # Iterate `num_cuda_graphs` and `NUM_TRIALS`.
    for num_cuda_graphs_idx, num_cuda_graphs in enumerate(NUM_CUDA_GRAPHS_LIST):
        for trial_idx in range(NUM_TRIALS):

            # Print progress.
            print()
            print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
            print(
                "[n %d/%d, t %d/%d] num_cuda_graphs: %d."
                % (
                    num_cuda_graphs_idx,
                    len(NUM_CUDA_GRAPHS_LIST),
                    trial_idx,
                    NUM_TRIALS,
                    num_cuda_graphs,
                )
            )
            print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
            print()
            time.sleep(2)

            # Environment variables.
            os.environ["CHECKPOINT_DIR"] = args.checkpoint_dir
            os.environ["TOKENIZER_MODEL"] = args.tokenizer_model
            os.environ["NUM_CUDA_GRAPHS"] = str(num_cuda_graphs)
            os.environ["INCOMING_REQUESTS_PER_STEP"] = str(INCOMING_REQUESTS_PER_STEP)
            os.environ["OUTPUT_PATH"] = get_output_path(num_cuda_graphs, trial_idx)

            # Run test.
            result = subprocess.run(
                [
                    "bash",
                    "tests/functional_tests/test_cases/gpt/gpt_dynamic_inference_tp1_pp1_583m_cuda_graphs_validation/cuda_graphs.sh",
                ],
                # capture_output=True, # uncomment to read stderr below
                # text=True,           # uncomment to read stderr below
            )
            assert result.returncode == 0, result.stderr


def load_results(num_cuda_graphs: int) -> dict:
    """Load all trial outputs for a given `num_cuda_graphs`.

    Args:
        num_cuda_graphs (int): Number of cuda graphs used.

    Return:
        (dict) Dictionary containing test results.
    """

    # Load trial outputs.
    # The output JSON also holds non-request keys (throughput, memory, step counts)
    # after the requests, so only consider the per-request dict entries.
    results = []
    for t in range(NUM_TRIALS):
        output = json.load(open(get_output_path(num_cuda_graphs, t)))
        results.append([v for v in output.values() if isinstance(v, dict)][-1])

    # Use minimum latency across trials.
    min_latency = min(r["latency"] for r in results)

    # Initialize merged result. (All values should be identical except latency.)
    result = {**results[0], "latency": min_latency}

    # Latency proxy is the inner product between `cuda_graph_request_count` and
    # its corresponding usage (i.e., number of times that cuda graph was used).
    if num_cuda_graphs == 0:
        result["latency_proxy"] = None
    else:
        result["latency_proxy"] = sum(
            int(k) * v for k, v in results[0]["cuda_graph_request_count_map"].items()
        )
        result["cuda_graph_request_count_map"] = {
            int(k): v for k, v in result["cuda_graph_request_count_map"].items()
        }

    return result


def validate_cuda_graph_request_counts(result_map: dict) -> None:
    """Validate `cuda_graph_request_count` usage across tests.

    For each test (i.e., each `num_cuda_graphs`), we validate how many times each
    cuda graph was used within the test.

    Args:
        result_map (dict): Map of `num_cuda_graphs` to test results.
    """

    # Expected counts maps 'num cuda graphs' to 'cuda graph request count usage'.
    expected_cuda_graph_request_count_maps = {
        0: None,
        # Graph sizes are now exponential (prefill/mixed) plus linear (decode-only), and the
        # largest graph is the context's 2132 tokens. Values below are the maps observed in CI
        # (identical on H100, GB200 and GB300).
        1: {2132: 505},
        4: {532: 57, 1066: 199, 2132: 249},
        8: {132: 8, 266: 17, 532: 32, 1066: 67, 2132: 160, 1780: 44, 1424: 45, 1068: 44, 712: 45, 356: 43},
        16: {
            132: 8,
            266: 17,
            532: 32,
            1066: 67,
            2132: 126,
            2002: 25,
            1848: 20,
            1694: 19,
            1540: 19,
            1386: 19,
            1232: 20,
            1078: 19,
            924: 19,
            770: 19,
            616: 20,
            462: 19,
            308: 19,
            154: 18,
        },
    }

    # Validate each test. (Debug logging: report every mismatch before asserting.)
    mismatched = []
    for n in NUM_CUDA_GRAPHS_LIST:
        expected_cuda_graph_request_count_map = expected_cuda_graph_request_count_maps[n]
        actual_cuda_graph_request_count_map = result_map[n]["cuda_graph_request_count_map"]
        matches = expected_cuda_graph_request_count_map == actual_cuda_graph_request_count_map
        print(
            "[debug] cuda_graph_request_count_map | num_cuda_graphs %d | match %s\n"
            "[debug]   expected: %s\n"
            "[debug]   actual:   %s"
            % (
                n,
                matches,
                expected_cuda_graph_request_count_map,
                actual_cuda_graph_request_count_map,
            )
        )
        if not matches:
            mismatched.append(n)
    assert not mismatched, f"cuda graph request count maps differ for num_cuda_graphs {mismatched}"


def validate_step_counts(result_map: dict) -> None:
    """Validate engine step counts.

    This value should be identical across all tests, regardless of whether cuda
    graphs are enabled or not.

    Args:
        result_map (dict): Map of `num_cuda_graphs` to test results.
    """
    gold_step_count = result_map[0]["step_count"]
    print(
        "[debug] step_count per num_cuda_graphs: %s"
        % {n: result_map[n]["step_count"] for n in NUM_CUDA_GRAPHS_LIST}
    )
    for n in NUM_CUDA_GRAPHS_LIST:
        assert result_map[n]["step_count"] == gold_step_count


def validate_latencies(result_map: dict) -> None:
    """Validate that latency decreases as we increase the number of cuda graphs.

    *Note*: This test is disabled for now, since the latency difference between
    these small tests is small, rendering this check unstable.

    Args:
        result_map (dict): Map of `num_cuda_graphs` to test results.
    """
    raise Exception("This check is currently disabled, for stability reasons.")
    latency_n0 = result_map[0]["total_time"]
    latency_n1 = result_map[1]["total_time"]
    latency_n8 = result_map[8]["total_time"]
    assert latency_n0 > latency_n1 > latency_n8


def validate_latency_proxies(result_map: dict) -> None:
    """Validate that the latency 'proxy' decreases as we increase the number of cuda graphs.

    Latency proxy is computed as the sum of `cuda_graph_request_count` *
    `cuda_graph_usage` for a given test.

    Args:
        result_map (dict): Map of `num_cuda_graphs` to test results.
    """
    print(
        "[debug] latency_proxy per num_cuda_graphs: %s"
        % {n: result_map[n]["latency_proxy"] for n in NUM_CUDA_GRAPHS_LIST}
    )
    prev_latency_proxy = None
    for n in NUM_CUDA_GRAPHS_LIST:
        crnt_latency_proxy = result_map[n]["latency_proxy"]
        if prev_latency_proxy is not None:
            assert crnt_latency_proxy < prev_latency_proxy
        prev_latency_proxy = crnt_latency_proxy


def validate_logprobs(result_map: dict) -> None:
    """Validate the logprob tensors.

    The logprobs should match whether cuda graphs are enabled or not, within `LOGPROB_ABS_TOL`
    (the same absolute tolerance the functional inference tests use). On H100 the last few
    generated tokens differ from the eager (0 graphs) run by up to ~1.4e-4, so bitwise
    equality is too strict there.

    Args:
        result_map (dict): Map of `num_cuda_graphs` to test results.
    """
    gold_logprobs = result_map[0]["logprobs"]
    gold = result_map[0]
    print(
        "[debug] logprobs layout (request used for comparison): total %d | prompt_logprobs %d | "
        "generated_logprobs %d | generated_tokens %d"
        % (
            len(gold_logprobs),
            len(gold.get("prompt_logprobs") or []),
            len(gold.get("generated_logprobs") or []),
            len(gold.get("generated_tokens") or []),
        )
    )
    unequal = []
    for n in NUM_CUDA_GRAPHS_LIST:
        logprobs = result_map[n]["logprobs"]
        diffs = [(i, a, b) for i, (a, b) in enumerate(zip(logprobs, gold_logprobs)) if a != b]
        print(
            "[debug] logprobs | num_cuda_graphs %d | equal %s | len %d vs %d (n=0) | "
            "%d differing positions | max abs diff %s"
            % (
                n,
                logprobs == gold_logprobs,
                len(logprobs),
                len(gold_logprobs),
                len(diffs),
                max((abs(a - b) for _, a, b in diffs), default=0.0),
            )
        )
        for i, a, b in diffs[:20]:
            print("[debug]   idx %d: %r (n=%d) vs %r (n=0)" % (i, a, n, b))
        within_tol = len(logprobs) == len(gold_logprobs) and all(
            math.isclose(a, b, abs_tol=LOGPROB_ABS_TOL) for a, b in zip(logprobs, gold_logprobs)
        )
        print(
            "[debug] logprobs | num_cuda_graphs %d | within abs_tol %g: %s"
            % (n, LOGPROB_ABS_TOL, within_tol)
        )
        if not within_tol:
            unequal.append(n)
    assert (
        not unequal
    ), f"logprobs differ from num_cuda_graphs=0 by more than {LOGPROB_ABS_TOL} for num_cuda_graphs {unequal}"


def validate_results() -> None:
    """Validate test results, by running various checks."""

    # Load results.
    result_map = {n: load_results(n) for n in NUM_CUDA_GRAPHS_LIST}

    # Validate. (Debug logging: run every check and report each outcome, then fail
    # if any failed, so one run shows all failures rather than only the first.)
    validators = [
        validate_cuda_graph_request_counts,
        validate_step_counts,
        # validate_latencies, # disabled for now due to noisy timing.
        validate_latency_proxies,
        validate_logprobs,
    ]
    failures = []
    for validator in validators:
        try:
            validator(result_map)
            print("[debug] %s: PASSED" % validator.__name__)
        except AssertionError as e:
            print("[debug] %s: FAILED (%s)" % (validator.__name__, e))
            failures.append(validator.__name__)
    assert not failures, f"cuda graph validation failed: {failures}"

    # Success.
    print("~~~")
    print("success ... dynamic inference cuda graph tests.")
    print("~~~")


def main() -> None:
    """Run and validate inference tests."""

    # Arguments.
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", required=True, help="Path to checkpoint directory.")
    parser.add_argument("--tokenizer-model", required=True, help="Path to tokenizer model.")
    args = parser.parse_args()

    # Clear output directory with json results.
    clear_output_dir()

    # Run inference with varying number of cuda graphs.
    run_tests(args)

    # Validate results between tests.
    validate_results()


if __name__ == "__main__":
    main()
