# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Independent scalar sampling and linear-flow expectations for DiT noise."""

import math
import unittest

import torch

from megatron.core.models.dit.noise import (
    DiTNoiseConfig,
    interpolate_noise,
    linear_flow_pair,
    sample_noise_level,
    shift_noise_level,
)


class TestDiTNoise(unittest.TestCase):
    def test_uniform_sampler_preserves_scalar_draw_and_rng_state(self):
        actual_generator = torch.Generator().manual_seed(31)
        expected_generator = torch.Generator().manual_seed(31)
        before = torch.random.get_rng_state().clone()
        actual = sample_noise_level(DiTNoiseConfig(), generator=actual_generator)
        expected = torch.rand((), generator=expected_generator).item()
        self.assertEqual(actual, expected)
        # The next epsilon draw must begin at exactly the same RNG offset.
        torch.testing.assert_close(
            torch.randn(7, generator=actual_generator),
            torch.randn(7, generator=expected_generator),
            rtol=0,
            atol=0,
        )
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def test_logit_normal_affine_gaussian_and_extreme_finite_parameters(self):
        for mean, std in ((0.0, 1.0), (-0.7, 1.4), (1e300, 1e300), (-1e300, 1e300)):
            with self.subTest(mean=mean, std=std):
                policy = DiTNoiseConfig(
                    timestep_distribution="logit-normal", logit_mean=mean, logit_std=std
                )
                actual_generator = torch.Generator().manual_seed(73)
                expected_generator = torch.Generator().manual_seed(73)
                z = torch.randn((), generator=expected_generator).double()
                expected = torch.sigmoid(mean + std * z).item()
                actual = sample_noise_level(policy, generator=actual_generator)
                self.assertEqual(actual, expected)
                self.assertTrue(math.isfinite(actual))
                self.assertLessEqual(0.0, actual)
                self.assertLessEqual(actual, 1.0)
                torch.testing.assert_close(
                    torch.randn(3, generator=actual_generator),
                    torch.randn(3, generator=expected_generator),
                    rtol=0,
                    atol=0,
                )

    def test_shift_endpoints_and_shared_base_noise_fraction(self):
        for shift in (1e-300, 1.0, 12.0):
            with self.subTest(shift=shift):
                self.assertEqual(shift_noise_level(0.0, shift), 0.0)
                self.assertEqual(shift_noise_level(1.0, shift), 1.0)
        self.assertEqual(shift_noise_level(0.25, 4.0), 4.0 / 7.0)
        base = 0.375
        for shift in (12.0, 3.0):
            sigma = shift_noise_level(base, shift)
            recovered = sigma / (shift - (shift - 1) * sigma)
            self.assertAlmostEqual(recovered, base)

    def test_linear_flow_endpoints_direction_and_nonmutation(self):
        clean = torch.tensor([[-3.0, 2.0], [4.0, -1.0]])
        epsilon = torch.tensor([[1.0, -4.0], [2.0, 3.0]])
        original_clean, original_epsilon = clean.clone(), epsilon.clone()
        expected_target = torch.tensor([[-4.0, 6.0], [2.0, -4.0]])
        cases = (
            (0.0, clean, 1.0),
            (0.25, torch.tensor([[-2.0, 0.5], [3.5, 0.0]]), 0.75),
            (1.0, epsilon, 0.0),
        )
        for sigma, expected, model_time in cases:
            with self.subTest(sigma=sigma):
                noisy, target, time = linear_flow_pair(clean, epsilon, sigma)
                torch.testing.assert_close(noisy, expected, rtol=0, atol=0)
                torch.testing.assert_close(target, expected_target, rtol=0, atol=0)
                self.assertEqual(time, model_time)
                torch.testing.assert_close(noisy + (1 - time) * target, clean, rtol=0, atol=0)
        conditioned = interpolate_noise(clean, epsilon, clean_weight=0.999, noise_weight=1 - 0.999)
        torch.testing.assert_close(
            conditioned, 0.999 * clean + (1 - 0.999) * epsilon, rtol=0, atol=0
        )
        torch.testing.assert_close(clean, original_clean, rtol=0, atol=0)
        torch.testing.assert_close(epsilon, original_epsilon, rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "same shape"):
            linear_flow_pair(clean, epsilon[:1], 0.5)

    def test_rejects_invalid_noise_configuration_and_schedule_inputs(self):
        for kwargs in (
            {"timestep_distribution": "normal"},
            {"logit_mean": float("nan")},
            {"logit_mean": float("inf")},
            {"logit_std": 0.0},
            {"logit_std": -1.0},
            {"logit_std": float("nan")},
            {"logit_std": float("inf")},
            {"video_shift": 0.0},
            {"audio_shift": float("nan")},
            {"audio_shift": float("inf")},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                DiTNoiseConfig(**kwargs)
        for u, shift in ((-0.1, 1.0), (1.1, 1.0), (float("nan"), 1.0), (0.5, 0.0)):
            with self.subTest(u=u, shift=shift), self.assertRaises(ValueError):
                shift_noise_level(u, shift)


if __name__ == "__main__":
    unittest.main()
