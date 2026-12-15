# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Reproducible native-HF comparison for the xiaomi-mimo text bridge.

Run inside a GPU allocation. ``prepare`` downloads only pinned Python/config
files and writes a small BF16 proxy; it never downloads pretrained weights.
"""

import argparse
import json
import os
from pathlib import Path

import torch

SOURCE = "XiaomiMiMo/MiMo-V2.6-Flash-RL"
REVISION = "9ab15d2b55a7c40b0886b26ca22ef3b52f1d9f92"


def prepare(path):
    from huggingface_hub import snapshot_download
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedTokenizerFast

    source = snapshot_download(SOURCE, revision=REVISION, allow_patterns=["*.py", "config.json"])
    config = AutoConfig.from_pretrained(source, trust_remote_code=True)
    config.vision_config = config.audio_config = None
    config.num_nextn_predict_layers = 0
    config.hidden_size = 256
    config.intermediate_size = 512
    config.moe_intermediate_size = 256
    config.n_routed_experts = 8
    config.num_experts_per_tok = 2
    config.num_hidden_layers = 4
    config.hybrid_layer_pattern = [0, 1, 1, 0]
    config.moe_layer_freq = [0, 1, 1, 1]
    config.vocab_size = 512
    config.max_position_embeddings = 512
    config.pad_token_id = 0
    config.bos_token_id = 1
    config.eos_token_id = 2
    for name in (
        "image_token_id",
        "video_token_id",
        "vision_start_token_id",
        "vision_end_token_id",
        "audio_token_id",
        "audio_start_token_id",
        "audio_end_token_id",
    ):
        setattr(config, name, None)
    if hasattr(config, "quantization_config"):
        del config.quantization_config
    torch.manual_seed(1234)
    model = AutoModelForCausalLM.from_config(
        config, trust_remote_code=True, attn_implementation="eager"
    )
    model = model.to(torch.bfloat16).eval()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if parameter.ndim == 2:
                parameter.normal_(std=config.initializer_range)
            elif name.endswith("attention_sink_bias"):
                parameter.copy_(torch.linspace(-1, 1, parameter.numel()))
            elif name.endswith("e_score_correction_bias"):
                parameter.data = (12.0 + torch.linspace(-0.02, 0.02, parameter.numel())).float()
            else:
                parameter.fill_(1)
    size = sum(p.numel() * p.element_size() for p in model.parameters())
    assert size < 1_000_000_000, size
    model.save_pretrained(path)
    vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3}
    vocab.update({f"token_{i}": i for i in range(4, config.vocab_size)})
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="<pad>",
        bos_token="<bos>",
        eos_token="<eos>",
        unk_token="<unk>",
    ).save_pretrained(path)
    from megatron.bridge.models.xiaomi_mimo.xiaomi_mimo_bridge import XiaomiMiMoBridge

    XiaomiMiMoBridge().postprocess_hf_export_artifacts(path)
    print(json.dumps({"proxy_bytes": size, "source": SOURCE, "revision": REVISION}), flush=True)


def compare(args):
    from transformers import AutoModelForCausalLM

    from megatron.bridge import AutoBridge
    from megatron.core.distributed import DistributedDataParallelConfig
    from megatron.core.distributed.finalize_model_grads import finalize_model_grads
    from megatron.core.pipeline_parallel.schedules import get_forward_backward_func
    from megatron.core.process_groups_config import ProcessGroupCollection

    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    bridge = AutoBridge.from_hf_pretrained(args.path, trust_remote_code=True, text_only=True)
    config = bridge.get_model_config()
    parallelism = dict(
        tensor_model_parallel_size=args.tp,
        pipeline_model_parallel_size=args.pp,
        context_parallel_size=args.cp,
        expert_model_parallel_size=args.ep,
        sequence_parallel=args.tp > 1,
    )
    for name, value in parallelism.items():
        setattr(config.transformer, name, value)
    config.transformer.gradient_accumulation_fusion = False
    config.seq_length = args.seq_length
    config.transformer.pipeline_dtype = torch.bfloat16
    ddp = DistributedDataParallelConfig(
        grad_reduce_in_fp32=True,
        overlap_grad_reduce=False,
        use_megatron_fsdp=args.fsdp,
        megatron_fsdp_version=2,
        megatron_fsdp_main_grads_dtype=torch.float32,
        data_parallel_sharding_strategy="optim_grads_params" if args.fsdp else "no_shard",
    )
    if args.load_checkpoint:
        models = bridge.load_megatron_model(
            args.load_checkpoint,
            mp_overrides=parallelism,
            ddp_config=ddp,
            wrap_with_ddp=True,
            use_megatron_fsdp=args.fsdp,
        )
        config = models[0].model_config
    else:
        models = bridge.get_model(config, ddp_config=ddp, use_megatron_fsdp=args.fsdp)
    groups = ProcessGroupCollection.use_mpu_process_groups()
    config.transformer.finalize_model_grads_func = finalize_model_grads

    print("BUILT", sum(p.numel() for p in models[0].parameters()), flush=True)
    unwrapped = models[0]
    while hasattr(unwrapped, "module"):
        unwrapped = unwrapped.module
    work = dict(
        total_real_tokens_in_batch=args.seq_length, seqlen_squared_sum_in_batch=args.seq_length**2
    )
    forward_flops = unwrapped.estimate_flops(**work)
    training_flops = unwrapped.estimate_flops(**work, include_backward=True)
    assert 0 < forward_flops <= training_flops
    print("MODEL_FLOPS", forward_flops, training_flops, flush=True)
    exported = {
        w.param_name: w.weight
        for w in bridge.export_hf_weights(models, cpu=True, show_progress=False)
    }
    reference = (
        AutoModelForCausalLM.from_pretrained(
            args.path, trust_remote_code=True, dtype=torch.bfloat16, attn_implementation="eager"
        )
        .cuda()
        .eval()
    )
    # Transformers' loading path may replace the constructor's frozen Parameter.
    # Restore the trainability explicitly declared by MiMoV2Attention.__init__.
    for name, parameter in reference.named_parameters():
        if name.endswith("attention_sink_bias"):
            parameter.requires_grad_(False)
    state = reference.state_dict()
    assert set(exported) == set(state), (set(exported) - set(state), set(state) - set(exported))
    for key, value in exported.items():
        torch.testing.assert_close(value, state[key].cpu().to(value.dtype), rtol=0, atol=0)
    print("EXPORT_EXACT", len(exported), flush=True)
    # TE CP saves its backward intermediates in training mode. HF stays in
    # eval mode because its noaux_tc router rejects training; dropout is zero.
    model = models[0].train(not args.fsdp)
    tokens = (
        torch.arange(args.seq_length, device="cuda").unsqueeze(0) * 17 + 3
    ) % config.vocab_size
    positions = torch.arange(args.seq_length, device="cuda").unsqueeze(0)
    index = torch.arange(args.seq_length, device="cuda")
    distance = index[:, None] - index[None, :]
    masks = {}
    for kind, allowed in (
        ("full_attention", distance >= 0),
        (
            "sliding_window_attention",
            (distance >= 0) & (distance < config.transformer.xiaomi_mimo_window),
        ),
    ):
        masks[kind] = torch.zeros_like(distance, dtype=torch.bfloat16).masked_fill(
            ~allowed, torch.finfo(torch.bfloat16).min
        )[None, None]
    expected = reference(input_ids=tokens, attention_mask=masks, use_cache=False).logits
    if args.seq_length % (2 * args.cp):
        raise ValueError("Sequence length must be divisible by 2*CP.")
    cp_rank = groups.cp.rank()
    chunks = index.chunk(2 * args.cp)
    local_index = torch.cat((chunks[cp_rank], chunks[2 * args.cp - cp_rank - 1]))
    local_tokens = tokens[:, local_index]
    target = (local_tokens + 1) % config.vocab_size
    forward_backward = get_forward_backward_func()
    observations = []

    def forward_step(iterator, stage):
        output = stage(local_tokens, positions[:, local_index], None, runtime_gather_output=True)

        def loss_fn(logits):
            ref = expected[:, local_index].detach().float()
            diff = logits.float() - ref
            metrics = {
                "logits_max_abs": diff.abs().max().item(),
                "logits_relative_l2": (diff.norm() / ref.norm()).item(),
            }
            loss = torch.nn.functional.cross_entropy(
                logits.float().flatten(0, 1), target.flatten(), reduction="sum"
            )
            observations.append({**metrics, "loss": loss.item() / target.numel()})
            return (
                loss,
                torch.tensor(target.numel(), device="cuda"),
                {"loss": loss.detach() / target.numel()},
            )

        return output, loss_fn

    def run_step():
        for stage in models:
            stage.zero_grad_buffer()
            stage.zero_grad(set_to_none=True)
        return forward_backward(
            forward_step_func=forward_step,
            data_iterator=None,
            model=models,
            num_microbatches=1,
            seq_length=args.seq_length,
            micro_batch_size=1,
            forward_only=args.fsdp,
        )

    run_step()
    if observations:
        print(json.dumps({"rank": torch.distributed.get_rank(), **observations[-1]}), flush=True)
        assert observations[0]["logits_relative_l2"] < 0.01, observations[0]
    if not args.fsdp:
        grads = [getattr(p, "main_grad", p.grad) for p in model.parameters() if p.requires_grad]
        assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)
        print("BACKWARD_FINITE", len(grads), flush=True)
        # Compare gradients in native HF layout after the standard distributed reductions.
        reference_loss = torch.nn.functional.cross_entropy(
            expected.float().flatten(0, 1), ((tokens + 1) % config.vocab_size).flatten()
        )
        reference_loss.backward()
        saved = [(p, p.detach().clone()) for p in model.parameters() if p.requires_grad]
        try:
            with torch.no_grad():
                for parameter, _ in saved:
                    parameter.copy_(getattr(parameter, "main_grad", parameter.grad))
            converted_grads = dict(bridge.export_hf_weights(models, cpu=True, show_progress=False))
        finally:
            with torch.no_grad():
                for parameter, weight in saved:
                    parameter.copy_(weight)
        error_sq = reference_sq = 0.0
        worst = []
        for name, parameter in reference.named_parameters():
            if parameter.grad is None:
                continue
            ref = parameter.grad.float().cpu()
            actual = converted_grads[name].float()
            error = (actual - ref).square().sum().item()
            norm = ref.square().sum().item()
            error_sq += error
            reference_sq += norm
            worst.append(((error / max(norm, 1e-30)) ** 0.5, name))
        grad_error = (error_sq / reference_sq) ** 0.5
        print("GRADIENTS", grad_error, sorted(worst, reverse=True)[:8], flush=True)
        assert grad_error < 0.05, grad_error
        del converted_grads, saved, reference
        for stage in models:
            stage.train()
        # A small fixed BSHD batch makes this a basic checkpoint-loaded update check.
        # FP32 SGD master copies avoid BF16 update rounding hiding a no-op.
        master = [(p, p.detach().float().clone()) for p in model.parameters() if p.requires_grad]
        for step in range(args.train_steps):
            if step:
                run_step()
            with torch.no_grad():
                for parameter, fp32 in master:
                    fp32.add_(getattr(parameter, "main_grad", parameter.grad), alpha=-0.05)
                    assert torch.isfinite(fp32).all()
                    parameter.copy_(fp32)
        print("TRAIN_LOSSES", [x["loss"] for x in observations], flush=True)
    if args.export:
        bridge.save_hf_pretrained(
            models, args.export, show_progress=False, weight_dtype=torch.bfloat16
        )
    if args.checkpoint:
        bridge.save_megatron_model(models, args.checkpoint)
    print("PASS", vars(args), flush=True)
    from megatron.core.parallel_state import destroy_model_parallel

    torch.cuda.synchronize()
    torch.distributed.barrier()
    destroy_model_parallel()
    torch.distributed.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("action", choices=["prepare", "compare"])
    parser.add_argument("path", type=Path)
    for name in ("tp", "pp", "cp", "ep"):
        parser.add_argument(f"--{name}", type=int, default=1)
    parser.add_argument("--seq-length", type=int, default=256)
    parser.add_argument("--train-steps", type=int, default=3)
    parser.add_argument("--fsdp", action="store_true")
    parser.add_argument("--export", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--load-checkpoint", type=Path)
    args = parser.parse_args()
    prepare(args.path) if args.action == "prepare" else compare(args)


if __name__ == "__main__":
    main()
