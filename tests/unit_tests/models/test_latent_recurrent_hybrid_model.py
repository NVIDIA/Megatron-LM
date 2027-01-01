# Copyright (c) 2025-2026, NVIDIA CORPORATION. All rights reserved.

import pytest
import torch

from megatron.core.dist_checkpointing import load, save
from megatron.core.models.hybrid.hybrid_block import HybridStack
from megatron.core.models.hybrid.hybrid_layer_specs import (
    gated_delta_product_stack_spec,
    hybrid_stack_spec,
)
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.models.latent_recurrent import (
    LatentRecurrentBlock,
    LatentRecurrentConfig,
    LatentRecurrentHybridModel,
)
from megatron.core.models.latent_recurrent.latent_recurrent_utils import sample_n_loops
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import TransformerConfig, WideResidualConfig
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import Utils

PATTERN = "M*-M*-"  # input: M*, recurrent: -M, output: *-
SPLIT = dict(n_input_layers=2, n_recurrent_layers=2, n_output_layers=2)
# Stock Mamba2 hybrid and the GatedDeltaProduct hybrid (pattern symbol 'M' = GDP mixer).
SPECS = pytest.mark.parametrize(
    "spec", [hybrid_stack_spec, gated_delta_product_stack_spec], ids=["mamba2", "gdp"]
)


# GatedDeltaProductMixer needs explicit head geometry (values from tests/unit_tests/ssm/
# test_gated_delta_product.py, divisibility-safe at hidden_size 256), and its chunked kernel
# only accepts bfloat16.
GDP_CONFIG = dict(
    mamba_num_heads=4,
    mamba_head_dim=64,
    mamba_num_groups=2,
    mamba_state_dim=128,
    bf16=True,
    params_dtype=torch.bfloat16,
)


def _transformer_config(spec=hybrid_stack_spec, **overrides):
    if spec is gated_delta_product_stack_spec:
        overrides = {**GDP_CONFIG, **overrides}
    return TransformerConfig(
        num_layers=6,
        hidden_size=256,
        num_attention_heads=4,
        use_cpu_initialization=True,
        **overrides,
    )


def _build_lr_model(spec=hybrid_stack_spec, **rc_overrides):
    rc = LatentRecurrentConfig(**SPLIT, **rc_overrides)
    return LatentRecurrentHybridModel(
        config=_transformer_config(spec),
        hybrid_stack_spec=spec,
        latent_recurrent_config=rc,
        vocab_size=100,
        max_sequence_length=8,
        hybrid_layer_pattern=PATTERN,
    )


def _build_flat_model(spec=hybrid_stack_spec):
    return HybridModel(
        config=_transformer_config(spec),
        hybrid_stack_spec=spec,
        vocab_size=100,
        max_sequence_length=8,
        hybrid_layer_pattern=PATTERN,
    )


def _inputs(model, micro_batch_size=2):
    s = model.max_sequence_length
    data = list(range(s))
    input_ids = torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
    position_ids = input_ids.clone()
    attention_mask = torch.ones((micro_batch_size, 1, s, s), dtype=bool).cuda()
    return input_ids, position_ids, attention_mask


def _copy_flat_into_lr(flat: HybridModel, lr: LatentRecurrentHybridModel):
    """Copy a flat HybridModel's weights into the latent-recurrent model by global layer index."""
    lr.embedding.load_state_dict(flat.embedding.state_dict())
    lr.output_layer.load_state_dict(flat.output_layer.state_dict())
    for flat_layer, lr_layer in zip(flat.decoder.layers, lr.decoder.layers, strict=True):
        assert flat_layer.layer_number == lr_layer.layer_number
        lr_layer.load_state_dict(flat_layer.state_dict())
    lr.decoder.output_block.final_norm.load_state_dict(flat.decoder.final_norm.state_dict())


def _sharded_keys(model):
    return sorted(
        entry.key for entry in model.sharded_state_dict().values() if hasattr(entry, 'key')
    )


class TestLatentRecurrentHybridModel:

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_constructor(self):
        model = _build_lr_model(n_recurrent_loops=3)
        decoder = model.decoder
        assert isinstance(decoder, LatentRecurrentBlock)
        for block, n in (
            (decoder.input_block, 2),
            (decoder.recurrent_block, 2),
            (decoder.output_block, 2),
        ):
            assert isinstance(block, HybridStack)
            assert len(block.layers) == n
        # Globally unique, contiguous 1-based layer numbers across the sub-blocks.
        assert [layer.layer_number for layer in decoder.layers] == [1, 2, 3, 4, 5, 6]
        assert decoder.layer_type_list == list(PATTERN)
        assert decoder.num_layers_per_pipeline_rank == 6
        # Only the output block owns a final norm.
        assert hasattr(decoder.output_block, 'final_norm')
        assert not hasattr(decoder.input_block, 'final_norm')
        assert not hasattr(decoder.recurrent_block, 'final_norm')
        assert not hasattr(decoder, 'final_norm')

    def test_param_free_transforms_match_flat_param_count(self):
        lr = _build_lr_model()
        flat = _build_flat_model()
        n_lr = sum(p.numel() for p in lr.parameters())
        n_flat = sum(p.numel() for p in flat.parameters())
        assert n_lr == n_flat

    def test_physical_layers_cover_every_layer_once(self):
        decoder = _build_lr_model().decoder
        physical = decoder.physical_layers()
        assert [layer.layer_number for layer in physical] == [1, 2, 3, 4, 5, 6]
        assert len({id(layer) for layer in physical}) == 6

    @SPECS
    def test_flat_checkpoint_keys(self, spec):
        lr = _build_lr_model(spec)
        flat = _build_flat_model(spec)
        assert _sharded_keys(lr) == _sharded_keys(flat)

    @SPECS
    def test_single_loop_matches_flat_model(self, spec):
        """k=1 with identity transforms is the flat model with the same weights."""
        lr = _build_lr_model(
            spec,
            n_recurrent_loops=1,
            initial_state="input_copy",
            input_transform="state_identity",
            output_transform="replace",
        )
        flat = _build_flat_model(spec)
        _copy_flat_into_lr(flat, lr)
        lr.cuda().eval()
        flat.cuda().eval()
        input_ids, position_ids, attention_mask = _inputs(lr)
        with torch.no_grad():
            out_lr = lr(input_ids, position_ids, attention_mask)
            out_flat = flat(input_ids, position_ids, attention_mask)
        torch.testing.assert_close(out_lr, out_flat)

    def test_flat_checkpoint_training_continuation(self, tmp_path_dist_ckpt):
        """Restore a flat checkpoint and compare accumulated gradients and an AdamW update."""
        flat = _build_flat_model().cuda()
        looped = _build_lr_model(n_recurrent_loops=1).cuda()
        with TempNamedDir(tmp_path_dist_ckpt / "flat_to_looped") as directory:
            save(flat.sharded_state_dict(), directory)
            looped.load_state_dict(load(looped.sharded_state_dict(), directory))

        # Compare by physical layer even though the decoder module paths differ.
        def parameters(model, norm):
            modules = [model.embedding, *model.decoder.layers, norm, model.output_layer]
            return {
                f"{idx}.{key}": p
                for idx, m in enumerate(modules)
                for key, p in m.named_parameters()
            }

        expected = parameters(flat, flat.decoder.final_norm)
        actual = parameters(looped, looped.decoder.output_block.final_norm)
        assert expected.keys() == actual.keys()
        assert set(actual.values()) == set(looped.parameters())
        assert set(expected.values()) == set(flat.parameters())
        for key in expected:
            torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0, msg=key)

        tokens, positions, mask = _inputs(flat)
        for offset in (0, 8):
            # Replay identical dropout masks for each pair of forwards.
            outputs = []
            for model in (flat, looped):
                model_parallel_cuda_manual_seed(123 + offset)
                outputs.append(model(tokens + offset, positions, mask))
                outputs[-1].float().square().mean().backward()
            torch.testing.assert_close(outputs[0], outputs[1])
        for key in expected:
            assert expected[key].grad is not None, key
            torch.testing.assert_close(actual[key].grad, expected[key].grad, msg=key)
        for model in (flat, looped):
            torch.optim.AdamW(model.parameters(), lr=1e-3).step()
        for key in expected:
            torch.testing.assert_close(actual[key], expected[key], msg=key)

    @pytest.mark.parametrize("depth", [None, 2])
    def test_shared_gradients_match_unrolled_reference(self, depth):
        """Compare three shared uses against explicit unrolling with optional truncation."""
        from megatron.core.process_groups_config import ProcessGroupCollection

        class LinearStack(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([torch.nn.Linear(256, 256)])

            def forward(self, x, **kwargs):
                return self.layers[0](x)

        stack = LinearStack().cuda()
        block = LatentRecurrentBlock(
            config=_transformer_config(),
            recurrence_config=LatentRecurrentConfig(
                n_recurrent_layers=1,
                n_recurrent_loops=3,
                input_transform="residual",
                truncation_depth=depth,
            ),
            recurrent_block=stack,
            post_layer_norm=False,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        ).cuda()
        x = torch.randn(4, 2, 256, device="cuda", requires_grad=True)
        actual = block(x, attention_mask=None)
        linear = stack.layers[0]
        first = linear(x + x)
        if depth == 2:
            first = first.detach()
        expected = linear(linear(first + x) + x)
        torch.testing.assert_close(actual, expected)
        inputs = (x, linear.weight, linear.bias)
        grad = torch.randn_like(expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual, inputs, grad), torch.autograd.grad(expected, inputs, grad)
        )

    def test_multi_loop_forward_backward(self):
        model = _build_lr_model(
            n_recurrent_loops=3,
            input_transform="residual",
            output_transform="adaptive_delta",
            initial_base_alpha_raw=0.0,
        )
        model.cuda()
        input_ids, position_ids, attention_mask = _inputs(model)
        logits = model(input_ids, position_ids, attention_mask)
        assert logits.shape == (2, model.max_sequence_length, model.vocab_size)
        logits.sum().backward()
        # Every parameter (including the recurrent block, used 3x) received a gradient.
        for name, p in model.named_parameters():
            assert p.grad is not None, name

    def test_loop_count_changes_output(self):
        model = _build_lr_model(
            n_recurrent_loops=3, input_transform="residual", output_transform="residual"
        )
        model.cuda().eval()
        input_ids, position_ids, attention_mask = _inputs(model)
        with torch.no_grad():
            model.latent_recurrent_config.inference_n_recurrent_loops = 1
            out1 = model(input_ids, position_ids, attention_mask)
            model.latent_recurrent_config.inference_n_recurrent_loops = 3
            out3 = model(input_ids, position_ids, attention_mask)
        assert not torch.allclose(out1, out3)

    def test_wide_residual_rejected(self):
        with pytest.raises(NotImplementedError, match="wide residual"):
            LatentRecurrentHybridModel(
                config=_transformer_config(wide_residual=WideResidualConfig(num_streams=2)),
                hybrid_stack_spec=hybrid_stack_spec,
                latent_recurrent_config=LatentRecurrentConfig(**SPLIT),
                vocab_size=100,
                max_sequence_length=8,
                hybrid_layer_pattern=PATTERN,
            )

    def test_pattern_split_mismatch_raises(self):
        with pytest.raises(ValueError, match="n_input_layers"):
            LatentRecurrentHybridModel(
                config=_transformer_config(),
                hybrid_stack_spec=hybrid_stack_spec,
                latent_recurrent_config=LatentRecurrentConfig(
                    n_input_layers=1, n_recurrent_layers=2, n_output_layers=2
                ),
                vocab_size=100,
                max_sequence_length=8,
                hybrid_layer_pattern=PATTERN,
            )


def test_loop_sampling_is_deterministic_and_respects_distribution():
    rc = LatentRecurrentConfig(
        **SPLIT, n_recurrent_loops=4, recurrent_loop_distribution={4: 0.5, 2: 0.3, 1: 0.2}
    )
    draws = [sample_n_loops(rc, training=True, step=step) for step in range(2000)]
    assert draws == [sample_n_loops(rc, training=True, step=step) for step in range(2000)]
    assert set(draws) == {1, 2, 4}
    assert abs(draws.count(4) / len(draws) - 0.5) < 0.05
    # Eval ignores the distribution.
    assert sample_n_loops(rc, training=False) == 4
    rc.inference_n_recurrent_loops = 2
    assert sample_n_loops(rc, training=False) == 2


def test_rank_override_rotates_over_ranks():
    rc = LatentRecurrentConfig(**SPLIT, n_recurrent_loops=4, rank_loop_override_fraction=0.25)
    dp = 8
    for step in range(16):
        overridden = [
            sample_n_loops(rc, training=True, step=step, dp_rank=r, dp_world_size=dp) == 1
            for r in range(dp)
        ]
        assert sum(overridden) == 2
    # dp=1: override is inactive.
    assert sample_n_loops(rc, training=True, step=0, dp_rank=0, dp_world_size=1) == 4
