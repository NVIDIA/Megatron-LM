# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Small integer-time tests for the standalone SQLite analyzer."""

import random
import sqlite3
import tempfile
import unittest
from pathlib import Path

if __package__:
    from .pp_exposure import Activity, kernel_family, load, summarize, window
else:
    from pp_exposure import Activity, kernel_family, load, summarize, window


def event(a, b, family, node=1, name=""):
    return Activity(a * 1000000, b * 1000000, family, node, name, True)


class ExposureTests(unittest.TestCase):
    def test_competing_p2p_and_disjoint_coverage(self):
        data = [
            event(0, 10, "p2p"),
            event(5, 12, "p2p"),
            event(1, 4, "operator"),
            event(3, 8, "comm"),
            event(6, 7, "memory"),
            event(14, 19, "comm"),
        ]
        result = summarize(data, 0, 20_000_000, 14_000_000)
        self.assertEqual(result["raw_ms"], 17)
        self.assertEqual(result["union_ms"], 12)
        self.assertEqual(result["parallel_sendrecv_ms"], 5)
        self.assertEqual(result["exclusive_ms"], 5)
        self.assertEqual(result["with_operator_ms"], 3)
        self.assertEqual(result["with_comm_only_ms"], 3)
        self.assertEqual(result["with_memory_ms"], 1)
        self.assertEqual(result["idle_ms"], 3)
        self.assertEqual(result["pre_idle_ms"], 2)
        self.assertEqual(result["workload_ms"], 7)
        self.assertEqual(result["tail_ms"], 6)

    def test_fp32_trailing_scatter_validation(self):
        name = "ncclDevKernel_ReduceScatter_Sum_f32_RING"
        data = [event(0, 3, "p2p"), event(2, 4, "comm", 2, name), event(8, 12, "comm", 3, name)]
        self.assertEqual(window(data, 1), (0, 8_000_000, 12_000_000))
        with self.assertRaises(ValueError):
            window(data, 2)
        with self.assertRaises(ValueError):
            window(data, 4)
        with self.assertRaises(ValueError):
            window(data + [event(7, 9, "comm", 4, name)], 1)

    def test_random_integer_reference(self):
        rng = random.Random(77)
        for _ in range(50):
            rows = [
                (a, rng.randint(a + 1, 20), rng.choice(("p2p", "memory", "operator", "comm")))
                for a in (rng.randrange(20) for _ in range(17))
            ]
            active = [[f for a, b, f in rows if a <= t < b] for t in range(5, 19)]
            result = summarize([event(*r) for r in rows], 5_000_000, 19_000_000)
            self.assertEqual(result["union_ms"], sum("p2p" in s for s in active))
            self.assertEqual(result["exclusive_ms"], sum(set(s) == {"p2p"} for s in active))
            self.assertEqual(result["raw_ms"], sum(s.count("p2p") for s in active))
            self.assertEqual(result["idle_ms"], sum(not s for s in active))

    def test_sqlite_launch_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rank0.sqlite"
            db = sqlite3.connect(path)
            db.executescript("""
                CREATE TABLE StringIds(id INTEGER, value TEXT);
                INSERT INTO StringIds VALUES (1,'ncclDevKernel_SendRecv'), (2,'gemm');
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start, end, deviceId, shortName,
                                                        graphId, graphNodeId, correlationId);
                INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                    (0,9000000,0,1,9,1,77),(1000000,3000000,0,2,9,2,77),
                    (0,9000000,1,2,10,3,78),(3000000,4000000,0,2,0,0,79);
                CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET(start, end, deviceId, graphNodeId, correlationId);
                INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES (4000000,5000000,0,0,80);
            """)
            db.close()
            with self.assertRaises(ValueError):
                load(path)
            e = load(path, correlation=77)
            a, b, c = window(e)
            result = summarize(e, a, c, b)
            self.assertEqual(result["with_operator_ms"], 3)
            self.assertEqual(result["with_memory_ms"], 1)
            self.assertEqual(result["exclusive_ms"], 5)
            self.assertEqual(kernel_family("nccl_ep_jit_ht_dispatch_pull_kernel"), "comm")


if __name__ == "__main__":
    unittest.main()
