# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Compare CP attention forward/backward with CP=1 and independent FP32 math."""

import argparse
import json
import os
from pathlib import Path

import torch
from transformer_engine.pytorch import DotProductAttention


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    torch.distributed.init_process_group(
        'nccl', device_id=torch.device('cuda', int(os.environ['LOCAL_RANK']))
    )
    rank, cp = torch.distributed.get_rank(), torch.distributed.get_world_size()
    torch.backends.cuda.matmul.allow_tf32 = False
    lengths = [192, 320]
    indices, offset = [], 0
    for length in lengths:
        chunks = torch.arange(length, device='cuda').chunk(2 * cp)
        indices.append(torch.cat((chunks[rank], chunks[-rank - 1])) + offset)
        offset += length
    indices = torch.cat(indices)
    cu = torch.tensor([0, 192, 512], dtype=torch.int32, device='cuda')
    report = {}
    for sink in (False, True):
        torch.manual_seed(1234)
        groups = 8 if sink else 4
        inputs = [
            torch.randn(512, h, d, device='cuda', dtype=torch.bfloat16)
            for h, d in ((64, 192), (groups, 192), (groups, 128))
        ]
        upstream = torch.randn(512, 64 * 128, device='cuda', dtype=torch.bfloat16)
        offsets = torch.linspace(-1, 1, 64, device='cuda')
        reference_inputs = [x.float().requires_grad_() for x in inputs]
        expected_parts = []
        start = 0
        for length in lengths:
            q, k, v = [x[start : start + length].transpose(0, 1) for x in reference_inputs]
            scores = q @ k.repeat_interleave(64 // groups, dim=0).transpose(-1, -2) / 192**0.5
            pos = torch.arange(length, device='cuda')
            distance = pos[:, None] - pos[None, :]
            allowed = (distance >= 0) & ((distance < 128) if sink else True)
            scores = scores.masked_fill(~allowed, -torch.inf)
            if sink:
                scores = torch.cat((scores, offsets[:, None, None].expand(64, length, 1)), -1)
            probs = scores.softmax(-1)[..., :length]
            expected_parts.append(
                (probs @ v.repeat_interleave(64 // groups, dim=0))
                .transpose(0, 1)
                .reshape(length, -1)
            )
            start += length
        expected = torch.cat(expected_parts)
        expected_grads = torch.autograd.grad(expected, reference_inputs, upstream.float())

        for packed in (False, True):
            outputs = []
            for distributed in (False, True):
                attention = DotProductAttention(
                    num_attention_heads=64,
                    num_gqa_groups=groups,
                    kv_channels=(192, 128),
                    qkv_format='thd' if packed else 'bshd',
                    attn_mask_type='padding_causal' if packed else 'causal',
                    attention_dropout=0,
                    window_size=(127, 0) if sink else (-1, -1),
                    softmax_type='learnable' if sink else 'vanilla',
                    cp_group=torch.distributed.group.WORLD if distributed else None,
                    cp_global_ranks=list(range(cp)) if distributed else None,
                    cp_stream=torch.cuda.Stream() if distributed else None,
                    cp_comm_type='a2a' if sink else 'p2p',
                ).cuda()
                if sink:
                    attention.softmax_offset.requires_grad_(False)
                    attention.softmax_offset.data.copy_(offsets)
                print(
                    f"CASE rank={rank} sink={sink} packed={packed} distributed={distributed}",
                    flush=True,
                )
                selection = indices if distributed else torch.arange(512, device='cuda')
                selected = [x[selection].detach().requires_grad_() for x in inputs]
                if packed:
                    output = attention(
                        *selected,
                        cu_seqlens_q=cu,
                        cu_seqlens_kv=cu,
                        cu_seqlens_q_padded=cu,
                        cu_seqlens_kv_padded=cu,
                        max_seqlen_q=320,
                        max_seqlen_kv=320,
                    )
                else:
                    parts, start = [], 0
                    for length in lengths:
                        width = length // cp if distributed else length
                        parts.append(
                            attention(
                                *[
                                    x[start : start + width]
                                    .unsqueeze(0)
                                    .clone(memory_format=torch.contiguous_format)
                                    for x in selected
                                ]
                            ).squeeze(0)
                        )
                        start += width
                    output = torch.cat(parts)
                grads = torch.autograd.grad(output, selected, upstream[selection])
                outputs.append(
                    [x.detach() if distributed else x.detach()[indices] for x in (output, *grads)]
                )
            references = [x.detach()[indices] for x in (expected, *expected_grads)]

            def metrics(left, right):
                difference = left.double() - right.double()
                values = torch.stack((difference.square().sum(), right.double().square().sum()))
                maximum = difference.abs().max()
                torch.distributed.all_reduce(values)
                torch.distributed.all_reduce(maximum, op=torch.distributed.ReduceOp.MAX)
                return {
                    'relative_l2': float((values[0] / values[1]).sqrt()),
                    'max_absolute': float(maximum),
                }

            result = {}
            for label, left, right in (
                ('cp4_vs_cp1', outputs[1], outputs[0]),
                ('cp1_vs_fp32', outputs[0], references),
                ('cp4_vs_fp32', outputs[1], references),
            ):
                result[label] = {
                    name: metrics(a, b)
                    for name, a, b in zip(('output', 'dq', 'dk', 'dv'), left, right)
                }
            report[f'sink={sink},thd={packed}'] = result
            if rank == 0:
                print(json.dumps({f'sink={sink},thd={packed}': result}), flush=True)
    if rank == 0:
        args.output.write_text(json.dumps(report, indent=2) + '\n')
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
