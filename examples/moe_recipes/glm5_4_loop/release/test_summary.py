# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Sample accounting tests with the release-specific fixed workload."""

import unittest
from statistics import median

if __package__:
    from .summarize import summarize
else:
    from summarize import summarize


def _log(gbs=8, end=33, valid=1015809):
    for i in range(1, end + 1):
        yield (
            f"packed sequence stats iteration {i}: tokens={valid*gbs}.0 "
            f"squared_lengths={valid**2*gbs}.0 input_samples={gbs}"
        )
        ms = 1000 * i if i != 33 else 1000000
        yield (
            f"iteration {i}/ {end} | elapsed time per iteration (ms): {ms} | "
            f"global batch size: {gbs} | lm loss: 11 | indexer loss: 0.123 | grad norm: 2.0 | "
            "number of nan iterations: 0 | number of skipped iterations: 0 |"
        )


class SummaryTests(unittest.TestCase):
    def test_counts_scale_with_gbs(self):
        for gbs in (8, 16, 32):
            r = summarize(_log(gbs), '1m')
            self.assertEqual(r, summarize(_log(gbs, 32), '1m'))
            self.assertEqual(r['seconds_u13_to_u32'], list(range(13, 33)))
            work = 18052.029776469375 * gbs / 8
            self.assertAlmostEqual(r['pooled_useful_tf_per_gpu'], work / 22.5)
            self.assertAlmostEqual(
                r['median_useful_tf_per_gpu'], median(work / t for t in range(13, 33))
            )
            self.assertAlmostEqual(
                r['pooled_tokens_per_second_per_gpu'], 1015809 * gbs / 256 / 22.5
            )

    def test_pp7_preserves_total_work(self):
        log = list(_log(64, valid=126977))
        small = summarize(log, "128k", world_size=224)
        large = summarize(log, "128k", world_size=256)
        self.assertAlmostEqual(
            small["median_useful_tf_per_gpu"] * 224, large["median_useful_tf_per_gpu"] * 256
        )
        self.assertEqual(
            small["median_valid_tokens_per_second"], large["median_valid_tokens_per_second"]
        )
        self.assertAlmostEqual(small["pooled_valid_tokens_per_second"], 126977 * 64 / 22.5)
        with self.assertRaises(ValueError):
            summarize(_log(), "1m", world_size=224)

    def test_rejects_truncated_and_unhealthy_runs(self):
        with self.assertRaises(ValueError):
            summarize(list(_log())[:-2], '1m')
        for field in ('nan iterations', 'skipped iterations', 'grad norm'):
            log = list(_log())
            before = field + (': 2.0' if field == 'grad norm' else ': 0')
            log[31] = log[31].replace(before, field + (': nan' if field == 'grad norm' else ': 1'))
            with self.assertRaises(ValueError):
                summarize(log, '1m')
        with self.assertRaises(ValueError):
            summarize(_log(), '128k')


if __name__ == '__main__':
    unittest.main()
