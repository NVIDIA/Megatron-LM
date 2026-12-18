# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Phase 2 proxy checks: CP and BSHD/THD outputs, gradients, and one update.

Capture each layout in a fresh torchrun process. This isolated check uses TP/PP/EP
of one and explicitly sums CP gradients; native distributed training is separate.
"""

import argparse
import json
import os
from pathlib import Path

from support_common import (
    adapter,
    add_model_args,
    model_config,
    positive,
    runtime_record,
    teardown,
    token_error_summary,
    write_json,
)


def capture(args):
    import torch
    import torch.nn.functional as F

    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.process_groups_config import ProcessGroupCollection

    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    torch.manual_seed(args.seed)
    args.tp = args.pp = args.ep = args.etp = 1
    args.mfsdp_v2 = False
    if int(os.environ['WORLD_SIZE']) != args.cp:
        raise ValueError('Use exactly CP workers; this check isolates CP without DP/TP/PP/EP')
    if any(n % (2 * args.cp) or n <= 32 for n in args.lengths):
        raise ValueError('Lengths must exceed 32 and divide evenly into 2*CP chunks')
    bridge, cfg = model_config(args, sum(args.lengths))
    cfg.transformer.hidden_dropout = cfg.transformer.attention_dropout = 0.0
    # Separate BSHD forwards and one packed forward must optimize the same token loss.
    balancing = cfg.transformer.moe_router_load_balancing_type
    cfg.transformer.moe_aux_loss_coeff = (
        [0.0] * len(balancing) if isinstance(balancing, list) else 0.0
    )
    cfg.transformer.moe_z_loss_coeff = None
    (model,) = bridge.get_model(cfg, wrap_with_ddp=False)
    model.train()
    groups = ProcessGroupCollection.use_mpu_process_groups()
    rank = groups.cp.rank()
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output / 'run.json', runtime_record(args))
    torch.distributed.barrier()
    tokens, labels, mask, valid, position_ids, selections = [], [], [], [], [], []
    offset = 0
    for i, length in enumerate(args.lengths):
        # Right padding and a prompt mask exercise exclusions from logits/loss checks.
        pos = torch.arange(length, device='cuda')
        ids = (pos * 17 + 3 + i * 29) % cfg.vocab_size
        if args.perturb_first and i == 0:
            ids = (ids + 11) % cfg.vocab_size
        is_valid = pos < length - 5
        ids = ids.masked_fill(~is_valid, 0)
        tokens.append(ids)
        labels.append(ids.roll(-1))
        mask.append((pos >= 24) & (pos < length - 6))
        valid.append(is_valid)
        position_ids.append(pos)
        parts = pos.chunk(2 * args.cp)
        selections.append(torch.cat((parts[rank], parts[-rank - 1])) + offset)
        offset += length
    tokens, labels = torch.cat(tokens), torch.cat(labels)
    mask, valid, positions = torch.cat(mask), torch.cat(valid), torch.cat(position_ids)
    local = torch.cat(selections)
    denominator = mask.sum()
    if args.layout == 'thd':
        cu = torch.tensor(
            [0, *torch.tensor(args.lengths).cumsum(0).tolist()], device='cuda', dtype=torch.int32
        )
        packed = PackedSeqParams(
            qkv_format='thd',
            cu_seqlens_q=cu,
            cu_seqlens_kv=cu,
            cu_seqlens_q_padded=cu,
            cu_seqlens_kv_padded=cu,
            max_seqlen_q=max(args.lengths),
            max_seqlen_kv=max(args.lengths),
        )
        batches = [(local, packed)]
    else:
        batches = [(selection, None) for selection in selections]
    extension = adapter(args)
    diagnostic = None
    if extension and hasattr(extension, "layout_diagnostics"):
        diagnostic = extension.layout_diagnostics(model, args, tokens.cpu())
    elif args.diagnostics_input:
        raise ValueError("--diagnostics-input requires an adapter with layout_diagnostics")
    values, losses = [], []
    for selection, packed in batches:
        if diagnostic:
            diagnostic.before_forward(selection)
        logits = model(
            tokens[selection][None],
            positions[selection][None],
            None,
            packed_seq_params=packed,
            runtime_gather_output=True,
        )
        if not torch.isfinite(logits).all():
            raise ValueError('Nonfinite logits')
        loss = F.cross_entropy(logits.float().flatten(0, 1), labels[selection], reduction='none')
        loss = (loss * mask[selection]).sum() / denominator
        loss.backward()
        losses.append(loss.detach())
        values.append(logits.detach().cpu())
    loss = torch.stack(losses).sum()
    torch.distributed.all_reduce(loss, group=groups.cp)
    gradients, frozen, unused = {}, [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            frozen.append(name)
            if parameter.grad is not None:
                raise ValueError(f'Frozen parameter received a gradient: {name}')
            continue
        if parameter.grad is None:
            unused.append(name)
            continue
        gradient = parameter.grad.float()
        torch.distributed.all_reduce(gradient, group=groups.cp)
        if not torch.isfinite(gradient).all():
            raise ValueError(f'Nonfinite gradient: {name}')
        parameter.grad.copy_(gradient)
        if rank == 0:
            gradients[name] = gradient.cpu()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0)
    optimizer.step()
    record = {
        'positions': local.cpu(),
        'logits': torch.cat(values, dim=1),
        'tokens': tokens.cpu(),
        'valid': valid.cpu(),
        'loss_mask': mask.cpu(),
        'loss': float(loss),
        'frozen': frozen,
        'unused': unused,
    }
    if diagnostic:
        record['diagnostics'] = diagnostic.finish()
    if rank == 0:
        record['gradients'] = gradients
        record['updated'] = {
            n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad
        }
    torch.save(record, args.output / f'cp-{rank}.pt')
    torch.distributed.barrier()
    print(f"Rank {rank}: capture saved; entering teardown", flush=True)
    teardown()
    print(f"Rank {rank}: teardown complete", flush=True)


def compare(args):
    import torch

    def load(directory):
        run = json.loads((directory / 'run.json').read_text())
        parts = [
            torch.load(directory / f'cp-{r}.pt', map_location='cpu', weights_only=True)
            for r in range(run['arguments']['cp'])
        ]
        first = parts[0]
        count = torch.zeros(first['tokens'].numel(), dtype=torch.int)
        logits = torch.empty(1, count.numel(), first['logits'].shape[-1], dtype=torch.float64)
        for part in parts:
            for key in ('tokens', 'valid', 'loss_mask'):
                if not torch.equal(first[key], part[key]):
                    raise ValueError(f'Rank metadata differs: {key}')
            idx = part['positions']
            if idx.unique().numel() != idx.numel():
                raise ValueError('Duplicate local CP positions')
            count[idx] += 1
            logits[:, idx] = part['logits'].double()
        if not torch.all(count == 1):
            raise ValueError('Incomplete or repeated CP coverage')
        return first, logits, run

    a, x, arun = load(args.baseline)
    b, y, brun = load(args.candidate)
    for key in ('valid', 'loss_mask'):
        if not torch.equal(a[key], b[key]):
            raise ValueError(f'Comparison inputs differ: {key}')
    valid = a['valid']
    if args.isolation:
        first_length = arun['arguments']['lengths'][0]
        valid[:first_length] = False
        if not torch.equal(a['tokens'][first_length:], b['tokens'][first_length:]):
            raise ValueError('Later examples differ in isolation check')
        if torch.equal(a['tokens'][:first_length], b['tokens'][:first_length]):
            raise ValueError('Isolation check requires a changed first example')
    elif not torch.equal(a['tokens'], b['tokens']):
        raise ValueError('Comparison tokens differ')

    def metrics(left, right):
        left, right = left.double(), right.double()
        if not torch.isfinite(left).all() or not torch.isfinite(right).all():
            raise ValueError('Nonfinite comparison')
        norm = left.norm().item()
        delta = (left - right).norm().item()
        return {
            'exact': torch.equal(left, right),
            'relative_l2': delta / norm if norm else None,
            'difference_l2': delta,
            'reference_l2': norm,
            'max_absolute': (left - right).abs().max().item(),
        }

    baseline_logits, candidate_logits = x[:, valid], y[:, valid]
    tokens = token_error_summary(
        (candidate_logits - baseline_logits).norm(dim=-1)[0],
        baseline_logits.norm(dim=-1)[0],
        valid.nonzero(as_tuple=True)[0],
    )
    result = {
        'baseline': arun,
        'candidate': brun,
        'logits': {**metrics(baseline_logits, candidate_logits), **tokens},
        'loss_absolute': abs(a['loss'] - b['loss']),
        'baseline_loss': a['loss'],
        'candidate_loss': b['loss'],
        'frozen': a['frozen'],
        'unused': a['unused'],
        'acceptance': 'metrics only; assess against the agreed equality contract',
    }
    if not args.isolation:
        if a['frozen'] != b['frozen'] or a['unused'] != b['unused']:
            raise ValueError('Trainable/unused parameter coverage differs')
        for name in ('gradients', 'updated'):
            if a[name].keys() != b[name].keys():
                raise ValueError(f'Parameter coverage differs: {name}')
            result[name] = {key: metrics(a[name][key], b[name][key]) for key in a[name]}
            total_error = sum(row['difference_l2'] ** 2 for row in result[name].values())
            total_reference = sum(row['reference_l2'] ** 2 for row in result[name].values())
            result[name + '_summary'] = {
                'relative_l2': (total_error / total_reference) ** 0.5 if total_reference else None,
                'max_parameter_relative_l2': max(
                    row['relative_l2'] or 0 for row in result[name].values()
                ),
                'parameter_count': len(result[name]),
                'nonzero_difference_with_zero_reference': [
                    key
                    for key, row in result[name].items()
                    if row['reference_l2'] == 0 and row['difference_l2'] != 0
                ],
            }
    write_json(args.output, result)
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in ('gradients', 'updated', 'baseline', 'candidate')
            },
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    sub = subs.add_parser('capture')
    add_model_args(sub)
    sub.add_argument('--layout', choices=('bshd', 'thd'), required=True)
    sub.add_argument('--cp', type=positive, default=1)
    sub.add_argument('--lengths', nargs='+', type=positive, default=[192, 320])
    sub.add_argument('--perturb-first', action='store_true')
    sub.add_argument(
        '--diagnostics-input', type=Path, help='Optional model-adapter diagnostic input'
    )
    sub.add_argument('--output', type=Path, required=True)
    sub = subs.add_parser('compare')
    sub.add_argument('--baseline', type=Path, required=True)
    sub.add_argument('--candidate', type=Path, required=True)
    sub.add_argument('--output', type=Path, required=True)
    sub.add_argument('--isolation', action='store_true')
    args = parser.parse_args()
    {'capture': capture, 'compare': compare}[args.command](args)


if __name__ == '__main__':
    main()
