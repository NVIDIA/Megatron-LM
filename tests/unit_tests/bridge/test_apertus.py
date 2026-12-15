# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Apertus conversion, stateful activation and text-only checkpoint coverage."""

import importlib.util
import os
import subprocess
import sys
from contextlib import suppress
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock, patch

import psutil
import pytest
import torch
from safetensors.torch import save_file
from transformers import ApertusConfig, ApertusForCausalLM
from transformers.activations import XIELUActivation

from megatron.bridge import AutoBridge
from megatron.bridge.hf_pretrained.state import SafeTensorsStateSource
from megatron.bridge.models.apertus.apertus_bridge import ApertusBridge
from megatron.bridge.models.apertus.apertus_builder import ApertusModelBuilder
from megatron.bridge.models.apertus.model_config import ApertusModelConfig
from megatron.bridge.models.apertus.modeling.mlp import ApertusMLP
from megatron.bridge.models.apertus.modeling.xielu import XIELU, _FusedXIELU, xielu
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.mlp import MLPSubmodules
from megatron.core.transformer.transformer_config import TransformerConfig

_IEEE_FP32 = os.environ.get("NVIDIA_TF32_OVERRIDE") == "0"


@pytest.fixture(autouse=True)
def hf_eager_xielu_reference(monkeypatch):
    # Keep the independent HF reference on its documented PyTorch formula even
    # when the optional extension is installed. Bridge still uses the real kernel.
    monkeypatch.setattr(XIELUActivation, "forward", XIELUActivation._xielu_python)


def _hf_config(**kwargs):
    values = dict(
        architectures=["ApertusForCausalLM"],
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=40,
        max_position_embeddings=65536,
        dtype="float32",
    )
    values.update(kwargs)
    return ApertusConfig(**values)


def _save_tokenizer(path, vocab_size=40):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    tokenizer = Tokenizer(WordLevel({str(i): i for i in range(vocab_size)}, unk_token="0"))
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="0", bos_token="1", eos_token="2", pad_token="3"
    ).save_pretrained(path)


def _wait_for_fp32_case(process, timeout=180):
    """Let torchrun reap its workers before propagating a test timeout."""
    try:
        returncode = process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        # torchrun workers start separate sessions, so killing its process group
        # alone cannot clean them up. Snapshot only this launch's descendants.
        workers = []
        with suppress(psutil.NoSuchProcess):
            workers = psutil.Process(process.pid).children(recursive=True)
        process.terminate()
        try:
            # torchrun allows workers 30 seconds to exit, then kills/reaps them.
            process.wait(timeout=45)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)
        finally:
            for worker in workers:
                with suppress(psutil.NoSuchProcess):
                    worker.kill()
            psutil.wait_procs(workers, timeout=10)
        raise
    if returncode:
        raise subprocess.CalledProcessError(returncode, process.args)


@pytest.fixture
def full_precision_gemm(monkeypatch, dtype, request, tmp_path):
    """Use the same FP32 GEMM precision in TE and PyTorch for numerical comparisons."""
    if dtype == torch.float32 and not _IEEE_FP32:
        # TE reads the precision environment at startup. Run this exact case on
        # this rank's GPU in a fresh process when the outer runner did not set it.
        device = torch.cuda.current_device()
        visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
        gpu = visible_devices.split(",")[device] if visible_devices else str(device)
        env = dict(os.environ)
        # The parent already selected this exact case; do not shard it a second time.
        env.pop("UNIT_TEST_SHARD", None)
        env.update(
            NVIDIA_TF32_OVERRIDE="0", TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="0", CUDA_VISIBLE_DEVICES=gpu
        )
        (tmp_path / "fp32").mkdir()
        with subprocess.Popen(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--rdzv-backend=c10d",
                "--rdzv-endpoint=127.0.0.1:0",
                "--local-addr=127.0.0.1",
                "--nproc-per-node=1",
                "-m",
                "pytest",
                "-q",
                request.node.nodeid,
                # Keep the child's shared checkpoint directory separate from
                # the parent session and other ranks' subprocesses.
                "--basetemp",
                str(tmp_path / "fp32" / "pytest"),
            ],
            env=env,
            start_new_session=True,
        ) as process:
            _wait_for_fp32_case(process)
        yield False
        return
    monkeypatch.setenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "0")
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield True
    torch.set_float32_matmul_precision(previous)


@pytest.fixture
def gpu_checkpoint_dir(tmp_path_dist_ckpt, request):
    """Share tiny HF fixtures across the ranks in the normal unit-test runner."""
    from tests.unit_tests.dist_checkpointing import TempNamedDir
    from tests.unit_tests.test_utilities import Utils

    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA for the production Transformer Engine builder.")
    Utils.initialize_model_parallel(1, 1)
    try:
        with TempNamedDir(
            tmp_path_dist_ckpt / request.node.name.replace("[", "_").replace("]", "_")
        ) as path:
            yield path
    finally:
        Utils.destroy_model_parallel()


def _transformer(**kwargs):
    values = dict(
        num_layers=2,
        hidden_size=8,
        num_attention_heads=2,
        ffn_hidden_size=16,
        use_cpu_initialization=True,
        activation_func=xielu,
        bias_activation_fusion=False,
        add_bias_linear=False,
    )
    values.update(kwargs)
    return TransformerConfig(**values)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_xielu_state_forward_backward_and_reload(dtype):
    actual = XIELU(config=_transformer(params_dtype=dtype))
    reference = XIELUActivation()
    reference.to(dtype=dtype)
    reference.load_state_dict(actual.state_dict())
    # Non-default persisted buffers must be used, including after a second load.
    state = actual.state_dict()
    state["beta"] = torch.tensor(0.25, dtype=dtype)
    state["eps"] = torch.tensor(-0.01, dtype=dtype)
    actual.load_state_dict(state)
    reference.load_state_dict(state)
    x = torch.tensor([-4.0, -0.01, 0.0, 0.01, 3.0], dtype=dtype, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    torch.testing.assert_close(actual(x), reference(y), rtol=0, atol=0)
    actual(x).sum().backward()
    reference(y).sum().backward()
    torch.testing.assert_close(x.grad, y.grad, rtol=0, atol=0)
    for name, parameter in actual.named_parameters():
        torch.testing.assert_close(parameter.grad, dict(reference.named_parameters())[name].grad)
        assert parameter.sum_gradients_across_tp_domain
    assert all(t.dtype == dtype for t in actual.state_dict().values())


def test_xielu_meta_materialization():
    with torch.device("meta"):
        module = XIELU(config=_transformer())
    assert all(t.is_meta for t in module.state_dict().values())
    module.to_empty(device="cpu")
    assert all(p.sum_gradients_across_tp_domain for p in module.parameters())
    module.reset_parameters()
    expected = XIELU(config=_transformer())
    for name, value in module.state_dict().items():
        torch.testing.assert_close(value, expected.state_dict()[name], rtol=0, atol=0)


@pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) < 2, reason="Requires a multi-rank launch"
)
def test_xielu_tp_gradient_sum_and_checkpoint(tmp_path):
    from megatron.core import dist_checkpointing
    from megatron.core.distributed.finalize_model_grads import (
        _allreduce_non_tensor_model_parallel_grads,
    )

    owns_default_group = not torch.distributed.is_initialized()
    if owns_default_group:
        torch.distributed.init_process_group(backend="gloo")
    group = torch.distributed.new_group(backend="gloo")
    try:
        rank, size = group.rank(), group.size()
        config = _transformer()
        reference = XIELU(config=config)
        # Exercise the parameter flags after the real meta materialization path.
        with torch.device("meta"):
            local = XIELU(config=config)
        local.to_empty(device="cpu")
        local.reset_parameters()
        x = torch.linspace(-3, 3, 8 * size).reshape(2, 4 * size)
        reference(x).sum().backward()
        local(x.chunk(size, dim=-1)[rank]).sum().backward()
        local.ddp_config = SimpleNamespace(use_megatron_fsdp=False)
        _allreduce_non_tensor_model_parallel_grads([local], config, group)
        for name, parameter in local.named_parameters():
            torch.testing.assert_close(
                parameter.grad, dict(reference.named_parameters())[name].grad
            )

        dp_groups = [torch.distributed.new_group([r], backend="gloo") for r in range(size)]
        dp_group = dp_groups[rank]
        try:
            torch.manual_seed(123)
            mlp = ApertusMLP(config, MLPSubmodules(_Linear, _Linear), tp_group=group)
            expected = {name: value.clone() for name, value in mlp.state_dict().items()}
            metadata = {"dp_cp_group": dp_group}
            sharded = mlp.sharded_state_dict(metadata=metadata)
            assert sharded["activation_func.alpha_p"].replica_id == (0, rank, 0)
            paths = [str(tmp_path / "checkpoint") if rank == 0 else None]
            torch.distributed.broadcast_object_list(paths, src=0, group=group)
            from pathlib import Path

            path = Path(paths[0])
            if rank == 0:
                path.mkdir()
            torch.distributed.barrier(group)
            dist_checkpointing.save(sharded, path)
            with torch.no_grad():
                for value in mlp.state_dict().values():
                    value.zero_()
            loaded = dist_checkpointing.load(mlp.sharded_state_dict(metadata=metadata), path)
            mlp.load_state_dict(loaded, strict=True)
            for name, value in mlp.state_dict().items():
                torch.testing.assert_close(value, expected[name], rtol=0, atol=0)
        finally:
            torch.distributed.destroy_process_group(dp_group)
    finally:
        torch.distributed.destroy_process_group(group)
        if owns_default_group:
            torch.distributed.destroy_process_group()


def test_separate_output_width_trims_weights_and_scales():
    bridge = ApertusBridge()
    bridge.hf_config = SimpleNamespace(vocab_size=37, output_vocab_size=23)
    for suffix, rows, expected_rows in (("", 40, 23), ("_scale_inv", 10, 6)):
        task = SimpleNamespace(
            global_param_name="output_layer.weight" + suffix,
            mapping=SimpleNamespace(hf_param="lm_head.weight", scale_block_size=4),
            param_weight=None,
            megatron_module=None,
        )
        name = "lm_head.weight" + suffix
        result = bridge._truncate_vocab_padding(task, {name: torch.ones(rows, 4)})
        assert result[name].shape[0] == expected_rows


class _Linear(torch.nn.Linear):
    def __init__(self, input_size, output_size, *, config, bias, **kwargs) -> None:
        super().__init__(input_size, output_size, bias=bias, dtype=config.params_dtype)

    def forward(self, x):
        return super().forward(x), None


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_mlp_stateful_activation_recompute_and_gradients(device):
    from torch.utils.checkpoint import checkpoint

    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("CUDA is required")
        pytest.importorskip("xielu.ops")
    config = _transformer()
    mlp = ApertusMLP(config, MLPSubmodules(_Linear, _Linear), tp_group=Mock()).to(device)
    x = torch.randn(3, 2, 8, device=device, requires_grad=True)
    expected = torch.nn.functional.linear(
        mlp.activation_func(torch.nn.functional.linear(x, mlp.linear_fc1.weight)),
        mlp.linear_fc2.weight,
    )
    actual, _ = mlp(x)
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    gradients = {name: p.grad.clone() for name, p in mlp.named_parameters()}
    mlp.zero_grad()
    checkpoint(lambda inputs: mlp(inputs)[0], x, use_reentrant=False).sum().backward()
    for name, parameter in mlp.named_parameters():
        torch.testing.assert_close(parameter.grad, gradients[name])
    assert "activation_func.beta" in mlp.state_dict()


@pytest.mark.parametrize("pad_token_id", [None, 3, 7])
def test_config_round_trip_and_hybrid_mapping(pad_token_id):
    bridge = AutoBridge.from_hf_config(_hf_config(pad_token_id=pad_token_id))
    config = bridge.get_model_config()
    config.finalize()
    restored = ApertusModelConfig.from_dict(config.as_dict())
    restored.finalize()
    assert restored.get_builder_cls() is ApertusModelBuilder
    assert restored.hybrid_layer_pattern == "*-*-"
    exported = ApertusBridge.megatron_to_hf_config(restored)
    assert exported["num_hidden_layers"] == 2
    assert exported["hidden_act"] == "xielu"
    assert exported["vocab_size"] == 40
    assert exported["pad_token_id"] == pad_token_id
    assert exported["rope_scaling"]["rope_type"] == "llama3"
    registry = bridge._model_bridge.mapping_registry()
    assert (
        registry.megatron_to_hf_lookup(
            "decoder.layers.2.self_attention.q_layernorm.weight"
        ).hf_param
        == "model.layers.1.self_attn.q_norm.weight"
    )
    assert (
        registry.megatron_to_hf_lookup("decoder.layers.3.mlp.activation_func.alpha_p").hf_param
        == "model.layers.1.mlp.act_fn.alpha_p"
    )


def test_rejects_unsupported_rope_shape():
    config = _hf_config()
    config.rope_parameters["low_freq_factor"] = 2.0
    with pytest.raises(ValueError, match="low_freq_factor"):
        AutoBridge.from_hf_config(config).get_model_config()


def test_rejects_meta_initialization_before_hf_loading():
    config = AutoBridge.from_hf_config(_hf_config()).get_model_config()
    config.init_model_with_meta_device = True
    with pytest.raises(ValueError, match="requires materialized initialization"):
        config.finalize()


def _check_megatron_round_trip(bridge, source, destination, backend):
    expected = source.state_dict()
    config = bridge.get_model_config()
    config.init_model_with_meta_device = True
    with pytest.raises(ValueError, match="requires materialized initialization"):
        bridge.get_model(config, wrap_with_ddp=False, mixed_precision_wrapper=None)
    config.init_model_with_meta_device = False
    config.use_cpu_initialization = False
    config.attention_backend = backend
    config.make_vocab_size_divisible_by = 8
    config.gradient_accumulation_fusion = False
    models = bridge.get_model(
        config, wrap_with_ddp=False, mixed_precision_wrapper=None, device="cuda"
    )
    exported = dict(bridge.export_hf_weights(models, cpu=True, show_progress=False))
    assert set(exported) == set(expected)
    for name, tensor in expected.items():
        torch.testing.assert_close(exported[name], tensor, rtol=0, atol=0, msg=name)

    from megatron.core.tensor_parallel import model_parallel_cuda_manual_seed

    model_parallel_cuda_manual_seed(123)
    model = models[0]
    assert model.output_layer.weight.is_embedding_or_output_parameter
    assert model.output_layer.weight.tensor_model_parallel
    assert model.output_layer.weight.partition_dim == 0
    model.eval()
    source.cuda().eval()
    source.set_attn_implementation("eager")
    ids = torch.tensor([[1, 36, 4, 3]], device="cuda")
    positions = torch.arange(ids.shape[1], device="cuda").unsqueeze(0)
    labels = torch.tensor([[2, 6, 4, 0]], device="cuda")
    # Trailing sequence padding contributes no training loss.
    loss_mask = torch.tensor([[1, 1, 1, 0]], device="cuda")
    reference = source(ids).logits
    with patch.object(_FusedXIELU, "apply", wraps=_FusedXIELU.apply) as fused:
        actual = model(ids, positions, None, runtime_gather_output=True)
        using_fused_xielu = fused.call_count > 0
        print(f"Model forward fused xIELU calls: {fused.call_count}")
    width = reference.shape[-1]
    bf16 = config.params_dtype == torch.bfloat16
    torch.testing.assert_close(
        actual[..., :width], reference, rtol=2e-2 if bf16 else 2e-4, atol=2e-3 if bf16 else 2e-5
    )
    assert actual.shape == reference.shape
    expected_loss = torch.nn.functional.cross_entropy(
        reference.float().flatten(0, 1), labels.flatten(), reduction="none"
    ).reshape_as(labels)
    expected_loss = (expected_loss * loss_mask).sum() / loss_mask.sum()
    loss = (model(ids, positions, None, labels=labels) * loss_mask).sum() / loss_mask.sum()
    torch.testing.assert_close(
        loss, expected_loss, rtol=2e-3 if bf16 else 2e-5, atol=2e-4 if bf16 else 2e-6
    )
    loss.backward()
    expected_loss.backward()
    if bf16:
        # Small scalar gradients can cancel across tokens. Check both BF16 paths
        # against FP32 with identical quantized weights, keeping the same error bounds.
        fp32_source = deepcopy(source).float()
        fp32_source.zero_grad()
        fp32_logits = fp32_source(ids).logits
        fp32_loss = torch.nn.functional.cross_entropy(
            fp32_logits.flatten(0, 1), labels.flatten(), reduction="none"
        ).reshape_as(labels)
        ((fp32_loss * loss_mask).sum() / loss_mask.sum()).backward()
        fp32_gradients = {
            name: parameter.grad.cpu() for name, parameter in fp32_source.named_parameters()
        }

    # Reuse the conversion transforms to compare every parameter gradient in HF layout.
    saved = [(parameter, parameter.data) for parameter in model.parameters()]
    try:
        for parameter, _ in saved:
            assert parameter.grad is not None
            parameter.data = parameter.grad
        gradients = dict(bridge.export_hf_weights(models, cpu=True, show_progress=False))
    finally:
        for parameter, value in saved:
            parameter.data = value
    for name, parameter in source.named_parameters():
        expected_grad = parameter.grad.cpu()
        if bf16:
            # Fused TE and HF RMSNorm round at different points in BF16. Check the whole
            # gradient and its largest error without magnifying near-zero entries.
            if parameter.numel() == 1:
                fp32_grad = fp32_gradients[name]
                hf_error = (expected_grad.float() - fp32_grad).abs().max()
                assert hf_error <= 0.02 * fp32_grad.abs().max() + 2e-5, name
                expected_grad = fp32_grad
            difference = gradients[name].float() - expected_grad.float()
            relative_l2 = difference.norm() / expected_grad.float().norm().clamp_min(1e-7)
            relative_max = difference.abs().max() / expected_grad.float().abs().max().clamp_min(
                1e-7
            )
            print(
                f"BF16 gradient {name}: relative L2={relative_l2.item():.6g}, "
                f"max={relative_max.item():.6g}, absolute max={difference.abs().max().item():.6g}"
            )
            # CUDA xIELU and TE introduce additional BF16 rounding. Bound both
            # the HF BF16 comparison and the independent FP32 reference.
            l2_tolerance = 0.05 if using_fused_xielu else 0.02
            max_tolerance = 0.05 if using_fused_xielu else 0.03
            assert difference.norm() <= l2_tolerance * expected_grad.float().norm() + 2e-5, name
            assert (
                difference.abs().max() <= max_tolerance * expected_grad.float().abs().max() + 2e-5
            ), name
            fp32_grad = fp32_gradients[name]
            fp32_difference = gradients[name].float() - fp32_grad
            print(
                f"BF16 vs FP32 gradient {name}: relative L2="
                f"{(fp32_difference.norm() / fp32_grad.norm().clamp_min(1e-7)).item():.6g}, "
                f"absolute max={fp32_difference.abs().max().item():.6g}"
            )
            assert fp32_difference.norm() <= 0.05 * fp32_grad.norm() + 2e-5, name
            assert fp32_difference.abs().max() <= 0.05 * fp32_grad.abs().max() + 2e-5, name
        else:
            torch.testing.assert_close(
                gradients[name],
                expected_grad,
                rtol=5e-4,
                atol=2e-5,
                msg=lambda error: f"{name}: {error}",
            )
    assert torch.count_nonzero(model.embedding.word_embeddings.weight.grad[3]) == 0

    if config.output_vocab_size != config.vocab_size and not bf16:
        builder = config.get_builder_cls()(config)
        first = builder.build_model(model.pg_collection, pre_process=True, post_process=False)
        assert not hasattr(first, "output_layer")
        assert (
            first.embedding.word_embeddings.weight.shape
            == model.embedding.word_embeddings.weight.shape
        )
        del first

        # Exercise the output-stage role with externally supplied hidden states.
        last = builder.build_model(model.pg_collection, pre_process=False, post_process=True)
        assert not hasattr(last, "embedding")
        last.load_state_dict(
            {
                name: value
                for name, value in model.state_dict().items()
                if not name.startswith("embedding.")
            },
            strict=True,
        )
        last.eval()
        hidden = model.embedding(ids, positions).detach().requires_grad_()
        last.set_input_tensor(hidden)
        torch.testing.assert_close(
            last(ids, positions, None, runtime_gather_output=True), actual, rtol=0, atol=0
        )
        last_loss = (last(ids, positions, None, labels=labels) * loss_mask).sum() / loss_mask.sum()
        last_loss.backward()
        assert torch.isfinite(hidden.grad).all() and torch.count_nonzero(hidden.grad) > 0
        for name, parameter in last.named_parameters():
            torch.testing.assert_close(parameter.grad, dict(model.named_parameters())[name].grad)
        assert last.output_layer.weight.is_embedding_or_output_parameter
        del last

    # Exercise strict Bridge export and load using a freshly generated native HF config.
    bridge.save_hf_pretrained(models, destination, show_progress=False, strict=True)
    generated = type(source.config)(**type(bridge._model_bridge).megatron_to_hf_config(config))
    if torch.distributed.get_rank() == 0:
        generated.save_pretrained(destination)
    torch.distributed.barrier()
    reloaded = type(source).from_pretrained(destination).cuda().eval()
    reloaded.set_attn_implementation("eager")
    torch.testing.assert_close(reloaded(ids).logits, reference, rtol=0, atol=0)

    from megatron.core import dist_checkpointing

    checkpoint = destination.parent / "megatron"
    if torch.distributed.get_rank() == 0:
        checkpoint.mkdir()
    torch.distributed.barrier()
    metadata = {"dp_cp_group": model.pg_collection.dp_cp}
    dist_checkpointing.save(model.sharded_state_dict(metadata=metadata), checkpoint)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        for module in model.modules():
            if isinstance(module, XIELU):
                module.beta.zero_()
                module.eps.zero_()
    loaded = dist_checkpointing.load(model.sharded_state_dict(metadata=metadata), checkpoint)
    model.load_state_dict(loaded, strict=True)
    torch.testing.assert_close(
        model(ids, positions, None, runtime_gather_output=True), actual, rtol=0, atol=0
    )
    return models


@pytest.mark.parametrize(
    "dtype,backend",
    [
        (torch.float32, AttnBackend.local),
        (torch.bfloat16, AttnBackend.local),
        (torch.bfloat16, AttnBackend.auto),
    ],
)
def test_apertus_megatron_weight_round_trip(
    gpu_checkpoint_dir, dtype, backend, full_precision_gemm
):
    if not full_precision_gemm:
        return
    tmp_path = gpu_checkpoint_dir
    torch.manual_seed(123)
    source = (
        ApertusForCausalLM(_hf_config(dtype=str(dtype).removeprefix("torch.")))
        .to(dtype=dtype)
        .eval()
    )
    if torch.distributed.get_rank() == 0:
        source.save_pretrained(tmp_path)
        _save_tokenizer(tmp_path)
    torch.distributed.barrier()
    source = ApertusForCausalLM.from_pretrained(tmp_path).eval()
    _check_megatron_round_trip(
        AutoBridge.from_hf_pretrained(tmp_path), source, tmp_path / "export", backend
    )


@pytest.mark.parametrize(
    "dtype,backend",
    [
        (torch.float32, AttnBackend.local),
        (torch.bfloat16, AttnBackend.local),
        (torch.bfloat16, AttnBackend.auto),
    ],
)
@pytest.mark.skipif(
    importlib.util.find_spec("transformers.models.apertus1p5") is None,
    reason="Native Apertus 1.5 requires Transformers 5.24 or later.",
)
def test_apertus15_text_projection_native_export(
    gpu_checkpoint_dir, dtype, backend, full_precision_gemm
):
    if not full_precision_gemm:
        return
    tmp_path = gpu_checkpoint_dir
    pytest.importorskip("transformers.models.apertus1p5")
    from transformers import Apertus1p5Config, Apertus1p5TextConfig, Apertus1p5TextForCausalLM

    torch.manual_seed(123)
    text_config = Apertus1p5TextConfig(
        **{
            k: v
            for k, v in _hf_config().to_dict().items()
            if k not in ("model_type", "architectures")
        },
        output_vocab_size=24,
    )
    text_config.dtype = dtype
    source = Apertus1p5TextForCausalLM(text_config).to(dtype=dtype).eval()
    if torch.distributed.get_rank() == 0:
        source.save_pretrained(tmp_path / "original_text")
    torch.distributed.barrier()
    source = Apertus1p5TextForCausalLM.from_pretrained(tmp_path / "original_text").eval()
    full_config = Apertus1p5Config(
        text_config=text_config,
        architectures=["Apertus1p5ForConditionalGeneration"],
        vision_config={"codebook_size": 4},
        audio_config={"model_type": "wavtokenizer_encoder", "codebook_size": 4},
        image_token_id=23,
        audio_token_id=24,
        image_token_offset=25,
        audio_token_offset=29,
    )
    composite = {
        (
            name.replace("model.", "model.language_model.", 1)
            if name.startswith("model.")
            else name
        ): tensor
        for name, tensor in source.state_dict().items()
    }
    composite["model.visual.unused"] = torch.ones(3)
    if torch.distributed.get_rank() == 0:
        full_config.save_pretrained(tmp_path)
        _save_tokenizer(tmp_path)
        save_file(composite, tmp_path / "model.safetensors")
    torch.distributed.barrier()
    with pytest.raises(ValueError, match="text_only=True"):
        AutoBridge.from_hf_pretrained(tmp_path).get_model_config()
    bridge = AutoBridge.from_hf_pretrained(tmp_path, text_only=True)
    config = bridge.get_model_config()
    config.finalize()
    assert config.hf_model_text_only
    assert config.vocab_size == 40 and config.output_vocab_size == 24
    view = bridge.hf_pretrained.state
    assert set(view) == set(source.state_dict())
    for name, tensor in source.state_dict().items():
        torch.testing.assert_close(view[name], tensor, rtol=0, atol=0)
    models = _check_megatron_round_trip(bridge, source, tmp_path / "export", backend)
    assert models[0].embedding.word_embeddings.weight.shape[0] == 40
    assert models[0].output_layer.weight.shape[0] == 24
    projected = SafeTensorsStateSource(
        tmp_path, key_prefix_map={"model.language_model.": "model.", "lm_head.": "lm_head."}
    )
    destination = tmp_path / "text"
    if torch.distributed.get_rank() == 0:
        projected.save_generator(iter(view.items()), destination, strict=True)
        bridge.hf_pretrained.config.save_pretrained(destination)
    torch.distributed.barrier()
    reloaded = Apertus1p5TextForCausalLM.from_pretrained(destination).eval()
    # An input above the pruned output vocabulary remains meaningful.
    ids = torch.tensor([[1, 36, 4]])
    source.cpu().set_attn_implementation("eager")
    reloaded.set_attn_implementation("eager")
    torch.testing.assert_close(source(ids).logits, reloaded(ids).logits, rtol=0, atol=0)

    # A composite-derived bridge retains text_only when a replacement path is
    # supplied. Its standalone native export must remain a valid load source.
    with torch.no_grad():
        for parameter in models[0].parameters():
            parameter.zero_()
    bridge.load_hf_weights(models, hf_path=destination)
    exported = dict(bridge.export_hf_weights(models, cpu=True, show_progress=False))
    assert set(exported) == set(source.state_dict())
    for name, value in source.state_dict().items():
        torch.testing.assert_close(exported[name], value, rtol=0, atol=0, msg=name)
    native = AutoBridge.from_hf_pretrained(destination, text_only=True)
    native_config = native.get_model_config()
    assert native_config.vocab_size == 40 and native_config.output_vocab_size == 24
    assert set(native.hf_pretrained.state) == set(source.state_dict())
    assert native.text_only and native_config.hf_model_text_only
    # A native text source must also project a later composite replacement.
    with torch.no_grad():
        for parameter in models[0].parameters():
            parameter.zero_()
    native.load_hf_weights(models, hf_path=tmp_path)
    exported = dict(native.export_hf_weights(models, cpu=True, show_progress=False))
    assert set(exported) == set(source.state_dict())
    for name, value in source.state_dict().items():
        torch.testing.assert_close(exported[name], value, rtol=0, atol=0, msg=name)


@pytest.mark.parametrize("family", ["apertus", "apertus1p5"])
def test_unaligned_vocab_conversion_and_standard_loss(gpu_checkpoint_dir, family):
    """Conversion pads both matrices; Core loss includes ordinary alignment rows."""
    if family == "apertus1p5":
        pytest.importorskip("transformers.models.apertus1p5")
        from transformers import Apertus1p5TextConfig, Apertus1p5TextForCausalLM

        hf_config = Apertus1p5TextConfig(
            **{
                k: v
                for k, v in _hf_config(vocab_size=37).to_dict().items()
                if k not in ("model_type", "architectures")
            },
            output_vocab_size=23,
        )
        source = Apertus1p5TextForCausalLM(hf_config).eval()
        output_width = 23
    else:
        source = ApertusForCausalLM(_hf_config(vocab_size=37)).eval()
        output_width = 37
    path = gpu_checkpoint_dir
    if torch.distributed.get_rank() == 0:
        source.save_pretrained(path)
        _save_tokenizer(path, vocab_size=37)
    torch.distributed.barrier()
    bridge = AutoBridge.from_hf_pretrained(path)
    config = bridge.get_model_config()
    config.init_model_with_meta_device = False
    config.use_cpu_initialization = False
    config.make_vocab_size_divisible_by = 8
    config.attention_backend = AttnBackend.local
    config.gradient_accumulation_fusion = False
    models = bridge.get_model(
        config, wrap_with_ddp=False, mixed_precision_wrapper=None, device="cuda"
    )
    model = models[0].eval()
    assert model.embedding.word_embeddings.weight.shape[0] == 40
    assert model.output_layer.weight.shape[0] == (24 if family == "apertus1p5" else 40)
    assert torch.count_nonzero(model.embedding.word_embeddings.weight[37:]) == 0
    assert torch.count_nonzero(model.output_layer.weight[output_width:]) == 0
    exported = dict(bridge.export_hf_weights(models, cpu=True, show_progress=False))
    assert set(exported) == set(source.state_dict())
    for name, value in source.state_dict().items():
        torch.testing.assert_close(exported[name], value, rtol=0, atol=0, msg=name)
    from megatron.core.tensor_parallel import model_parallel_cuda_manual_seed

    model_parallel_cuda_manual_seed(123)
    ids = torch.tensor([[1, 36, 4, 5]], device="cuda")
    positions = torch.arange(ids.shape[1], device="cuda").unsqueeze(0)
    labels = torch.tensor([[2, 6, 4, 5]], device="cuda")
    logits = model(ids, positions, None, runtime_gather_output=True)
    assert torch.isfinite(logits).all()
    expected = torch.nn.functional.cross_entropy(logits.float().flatten(0, 1), labels.flatten())
    loss = model(ids, positions, None, labels=labels).mean()
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert torch.count_nonzero(model.embedding.word_embeddings.weight.grad[37:]) == 0
    assert torch.count_nonzero(model.output_layer.weight.grad[output_width:]) > 0


def test_fp32_timeout_reaps_torchrun_worker(tmp_path):
    import time

    worker = tmp_path / "idle_worker.py"
    pid_file = tmp_path / "worker.pid"
    worker.write_text(
        "import os, pathlib, sys, time\n"
        "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()))\n"
        "time.sleep(600)\n"
    )
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--rdzv-backend=c10d",
        "--rdzv-endpoint=127.0.0.1:0",
        "--local-addr=127.0.0.1",
        "--nproc-per-node=1",
        str(worker),
        str(pid_file),
    ]
    with subprocess.Popen(command, env=env, start_new_session=True) as process:
        child = None
        try:
            deadline = time.monotonic() + 60
            while not pid_file.exists() and process.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)
            assert pid_file.exists(), "torchrun worker did not start"
            child = psutil.Process(int(pid_file.read_text()))
            with pytest.raises(subprocess.TimeoutExpired):
                _wait_for_fp32_case(process, timeout=0.1)
            assert process.poll() is not None
            assert not child.is_running(), "timed-out FP32 worker survived cleanup"
        finally:
            # Keep a failing regression from leaving an idle worker behind.
            if child is not None:
                with suppress(psutil.NoSuchProcess):
                    child.kill()
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
