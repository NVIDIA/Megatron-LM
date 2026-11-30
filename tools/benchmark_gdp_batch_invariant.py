# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Compare prepared GDP recurrence throughput; no model projections or tokenization.

Run on one CUDA device, for example:
    uv run python tools/benchmark_gdp_batch_invariant.py --output results.json
    uv run python tools/benchmark_gdp_batch_invariant.py \
        --packed-lengths 128 128 4096 --updates 3 --output packed.json
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
import triton
from fla.ops.gated_delta_product import chunk_gated_delta_product
from triton.testing import do_bench_cudagraph

from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.ssm.ops.gdp import batch_invariant as bi
from megatron.core.ssm.ops.gdp import batch_invariant_mixer as mixer


def benchmark_packed(lengths, heads, updates):
    """Measure the actual packed training adapter, including indexing and its gradients."""
    total, key, value = sum(lengths), 128, 64

    def normalized(shape):
        return torch.nn.functional.normalize(torch.randn(shape, device="cuda"), dim=-1).bfloat16()

    xs = (
        normalized((1, total, heads, key)),
        normalized((1, total, updates, heads, key)),
        torch.randn(1, total, updates, heads, value, device="cuda", dtype=torch.bfloat16),
        -torch.rand(1, total, heads, device="cuda") * 0.1,
        torch.rand(1, total, updates, heads, device="cuda"),
    )
    for x in xs:
        x.requires_grad_()
    cu = torch.tensor([0, *lengths], dtype=torch.int32, device="cuda").cumsum(0, dtype=torch.int32)
    params = PackedSeqParams(qkv_format="thd", cu_seqlens_q=cu)
    torch.cuda.synchronize()
    start = time.perf_counter()
    plan = mixer._packed_plan(params, total)
    torch.cuda.synchronize()
    prepare_ms = 1000 * (time.perf_counter() - start)
    dy = torch.randn(1, total, heads, value, device="cuda", dtype=torch.bfloat16)

    def forward():
        return mixer._packed_train(xs, mixer._packed_plan(params, total), 16)

    def backward():
        return torch.autograd.grad(forward(), xs, dy)

    row = {
        "packed_lengths": lengths,
        "heads": heads,
        "updates": updates,
        "backend": "C16",
        "recurrence_rows": sum(batch * width for batch, width in plan.buckets),
        "plan_prepare_ms": prepare_ms,
        "forward_ms": do_bench_cudagraph(forward, rep=100),
        "forward_backward_ms": do_bench_cudagraph(backward, rep=100),
    }
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    grads = backward()
    torch.cuda.synchronize()
    row["forward_backward_peak_allocated_bytes"] = torch.cuda.max_memory_allocated() - baseline
    del grads
    return row


def main() -> None:
    """Measure forward, forward/backward, and steady-state single-token append."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--tokens", type=int, default=4096)
    parser.add_argument("--heads", type=int, default=24)
    parser.add_argument("--updates", type=int, nargs="+", default=[1, 3])
    parser.add_argument(
        "--packed-lengths",
        type=int,
        nargs="+",
        help="Benchmark C16 packed training for these sequence lengths instead of dense cases",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.packed_lengths is not None and (
        min(args.packed_lengths) < 0 or sum(args.packed_lengths) == 0
    ):
        parser.error("--packed-lengths requires nonnegative lengths and at least one real token")
    torch.manual_seed(123)
    torch.backends.cuda.matmul.allow_tf32 = False
    results = {
        "torch": torch.__version__,
        "triton": triton.__version__,
        "device": torch.cuda.get_device_name(),
        "source_sha256": hashlib.sha256(Path(bi.__file__).read_bytes()).hexdigest(),
        "measurement": "CUDA graph replay; prepared recurrence only; allocations captured",
        "cases": [],
    }
    if args.packed_lengths is not None:
        results["packed_adapter_sha256"] = hashlib.sha256(
            Path(mixer.__file__).read_bytes()
        ).hexdigest()
        results["cases"] = [
            benchmark_packed(args.packed_lengths, args.heads, updates) for updates in args.updates
        ]
        args.output.write_text(json.dumps(results, indent=2) + "\n")
        return
    for batch in args.batch:
        for updates in args.updates:
            tokens, heads, key, value = args.tokens, args.heads, 128, 64

            def normalized(shape: tuple[int, ...]) -> torch.Tensor:
                return torch.nn.functional.normalize(
                    torch.randn(shape, device="cuda"), dim=-1
                ).bfloat16()

            xs = (
                normalized((batch, tokens, heads, key)),
                normalized((batch, tokens, updates, heads, key)),
                torch.randn(
                    batch, tokens, updates, heads, value, device="cuda", dtype=torch.bfloat16
                ),
                -torch.rand(batch, tokens, heads, device="cuda") * 0.1,
                torch.rand(batch, tokens, updates, heads, device="cuda"),
            )
            for x in xs:
                x.requires_grad_()
            dy = torch.randn(batch, tokens, heads, value, device="cuda", dtype=torch.bfloat16)
            for backend in ("native", "C16", "C32"):
                block = 32 if backend == "C32" else 16

                def forward() -> torch.Tensor:
                    if backend == "native":
                        q, k, v, g, beta = xs
                        return chunk_gated_delta_product(
                            q, k.flatten(1, 2), v.flatten(1, 2), g, beta.flatten(1, 2), updates
                        )[0]
                    return bi.train(*xs, block_size=block)[0]

                def backward() -> tuple[torch.Tensor, ...]:
                    return torch.autograd.grad(forward(), xs, dy)

                forward_ms = do_bench_cudagraph(forward, rep=100)
                backward_ms = do_bench_cudagraph(backward, rep=100)
                row = {
                    "batch": batch,
                    "tokens": tokens,
                    "heads": heads,
                    "key": key,
                    "value": value,
                    "updates": updates,
                    "backend": backend,
                    "forward_ms": forward_ms,
                    "forward_backward_ms": backward_ms,
                }
                with torch.no_grad():
                    row["no_grad_forward_ms"] = do_bench_cudagraph(forward, rep=100)
                    torch.cuda.synchronize()
                    allocated = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    output = forward()
                    torch.cuda.synchronize()
                    row["no_grad_peak_allocated_bytes"] = (
                        torch.cuda.max_memory_allocated() - allocated
                    )
                    del output
                if backend != "native":
                    cache = bi.GDPCache.allocate(batch, heads, key, value, block_size=block)
                    one = tuple(x[:, :1].detach().contiguous() for x in xs)
                    detached = tuple(x.detach() for x in xs)
                    with torch.no_grad():
                        row["prefill_ms"] = do_bench_cudagraph(
                            lambda: bi.prefill(*detached, block_size=block), rep=100
                        )
                        row["append_prompt_ms"] = do_bench_cudagraph(
                            lambda: bi.append(*detached, cache), rep=100
                        )
                        row["decode_ms"] = do_bench_cudagraph(
                            lambda: bi.append(*one, cache), rep=100
                        )
                        # Measure snapshot traffic separately from the packed scan.
                        # Both calls continue the same live cache on every replay.
                        if tokens >= 256:
                            packed = tuple(
                                x.reshape(1, batch * tokens, *x.shape[2:]) for x in detached
                            )
                            cu = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * tokens
                            slots = torch.arange(batch, device="cuda", dtype=torch.int32)
                            positions = (
                                (
                                    cu[:-1, None]
                                    + torch.arange(256, tokens + 1, 256, device="cuda")[None, :]
                                )
                                .flatten()
                                .to(torch.int32)
                            )
                            snapshots = bi.GDPCache.allocate(
                                positions.numel(), heads, key, value, block_size=block
                            )
                            count = torch.tensor(
                                [positions.numel()], device="cuda", dtype=torch.int32
                            )
                            row["packed_append_ms"] = do_bench_cudagraph(
                                lambda: bi.append_packed(*packed, cache, cu, slots), rep=100
                            )
                            row["prefix_snapshot_append_ms"] = do_bench_cudagraph(
                                lambda: bi.append_packed(
                                    *packed,
                                    cache,
                                    cu,
                                    slots,
                                    snapshots=snapshots,
                                    snapshot_positions=positions,
                                    snapshot_count=count,
                                ),
                                rep=100,
                            )
                            row["prefix_snapshot_interval_tokens"] = 256
                results["cases"].append(row)
                print(json.dumps(row), flush=True)
                args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
