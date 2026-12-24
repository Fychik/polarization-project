import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from physics import (
    amp_pert,
    analyzer,
    analytic_intensity,
    apply_perturbation,
    crosstalk,
    crosstalk_rotation,
    encode,
    phase_pert,
    psnr,
    quality,
    recognized,
)


class PhysicsTests(unittest.TestCase):
    def setUp(self):
        self.i1 = np.array([[0.0, 0.25], [0.5, 1.0]])
        self.i2 = np.array([[1.0, 0.5], [0.25, 0.0]])

    def test_encoding_preserves_intensities_and_relative_phase(self):
        for phi0, phase_factor in ((0, 1), (math.pi / 2, 1j), (math.pi, -1)):
            with self.subTest(phi0=phi0):
                ex, ey = encode(self.i1, self.i2, phi0)
                self.assertTrue(np.iscomplexobj(ex))
                self.assertTrue(np.iscomplexobj(ey))
                np.testing.assert_allclose(np.abs(ex) ** 2, self.i1, atol=1e-12, rtol=0)
                np.testing.assert_allclose(np.abs(ey) ** 2, self.i2, atol=1e-12, rtol=0)
                np.testing.assert_allclose(ex.conj() * ey, np.sqrt(self.i1 * self.i2) * phase_factor,
                                           atol=1e-12, rtol=0)

    def test_ideal_channels_recover_sources(self):
        for phi0 in (0, math.pi / 2, math.pi):
            with self.subTest(phi0=phi0):
                ex, ey = encode(self.i1, self.i2, phi0)
                np.testing.assert_allclose(analyzer(ex, ey, 0), self.i1, atol=1e-12, rtol=0)
                np.testing.assert_allclose(analyzer(ex, ey, 90), self.i2, atol=1e-12, rtol=0)

    def test_numerical_model_matches_formula(self):
        for phi0 in (0, math.pi / 2, math.pi):
            ex, ey = encode(self.i1, self.i2, phi0)
            for theta in (30, 45, 60, 135):
                with self.subTest(phi0=phi0, theta=theta):
                    expected = analytic_intensity(self.i1, self.i2, theta, phi0)
                    np.testing.assert_allclose(analyzer(ex, ey, theta), expected, atol=1e-12, rtol=0)

    def test_interference_at_45_degrees(self):
        # Один пиксель с равными интенсивностями, один с разными и один без перекрытия.
        i1 = np.array([[1.0, 1.0, 0.0]])
        i2 = np.array([[1.0, 0.25, 1.0]])
        for phi0, expected in (
            (0, [[2.0, 1.125, 0.5]]),
            (math.pi / 2, [[1.0, 0.625, 0.5]]),
            (math.pi, [[0.0, 0.125, 0.5]]),
        ):
            with self.subTest(phi0=phi0):
                ex, ey = encode(i1, i2, phi0)
                np.testing.assert_allclose(analyzer(ex, ey, 45), expected, atol=1e-12, rtol=0)

    def test_phase_noise_preserves_separate_channels(self):
        for phi0 in (0, math.pi / 2, math.pi):
            with self.subTest(phi0=phi0):
                ex, ey = encode(self.i1, self.i2, phi0)
                px, py = phase_pert(ex, ey, 1.2, np.random.default_rng(1))
                np.testing.assert_allclose(analyzer(px, py, 0), self.i1, atol=1e-12, rtol=0)
                np.testing.assert_allclose(analyzer(px, py, 90), self.i2, atol=1e-12, rtol=0)

    def test_analyzer_axes_exclude_the_other_channel_exactly(self):
        ex, ey = encode(self.i1, np.zeros_like(self.i2), math.pi / 4)
        np.testing.assert_array_equal(analyzer(ex, ey, 90), np.zeros_like(self.i2))
        np.testing.assert_array_equal(analyzer(ex, ey, 180), analyzer(ex, ey, 0))

    def test_rounding_does_not_create_correlation_for_flat_channels(self):
        ex, ey = encode(self.i1, np.ones_like(self.i2), math.pi / 4)
        px, py = phase_pert(ex, ey, math.pi, np.random.default_rng(1))
        metrics = quality(analyzer(ex, ey, 90), analyzer(px, py, 90))
        self.assertEqual(metrics["psnr"], math.inf)
        self.assertTrue(math.isnan(metrics["corr"]))
        near_flat = np.array([[1.0, math.nextafter(1.0, 2.0)]])
        self.assertTrue(math.isnan(quality(near_flat, near_flat)["corr"]))

    def test_crosstalk_uses_required_formula(self):
        ex, ey = encode(self.i1, self.i2)
        px, py = crosstalk(ex, ey, 0.1)
        np.testing.assert_allclose(px, ex + 0.1 * ey)
        np.testing.assert_allclose(py, ey + 0.1 * ex)

    def test_rotation_preserves_total_intensity(self):
        ex, ey = encode(self.i1, self.i2, math.pi / 3)
        for alpha in (-math.pi / 7, math.pi / 5, math.pi / 2):
            with self.subTest(alpha=alpha):
                rx, ry = crosstalk_rotation(ex, ey, alpha)
                np.testing.assert_allclose(
                    np.abs(rx) ** 2 + np.abs(ry) ** 2,
                    self.i1 + self.i2, atol=1e-12, rtol=0,
                )

    def test_rotation_by_pi_over_two(self):
        ex, ey = encode(self.i1, self.i2, math.pi / 3)
        rx, ry = crosstalk_rotation(ex, ey, math.pi / 2)
        np.testing.assert_allclose(rx, -ey, atol=1e-12, rtol=0)
        np.testing.assert_allclose(ry, ex, atol=1e-12, rtol=0)

    def test_zero_perturbations_preserve_field(self):
        ex, ey = encode(self.i1, self.i2, math.pi / 3)
        rng = np.random.default_rng(1)
        for kind in ("amplitude", "phase", "crosstalk"):
            with self.subTest(kind=kind):
                px, py = apply_perturbation(ex, ey, kind, 0.0, rng)
                np.testing.assert_array_equal(px, ex)
                np.testing.assert_array_equal(py, ey)
        rx, ry = crosstalk_rotation(ex, ey, 0.0)
        np.testing.assert_array_equal(rx, ex)
        np.testing.assert_array_equal(ry, ey)

    def test_random_noise_is_reproducible(self):
        ex, ey = encode(self.i1, self.i2, math.pi / 3)
        for perturb in (amp_pert, phase_pert):
            with self.subTest(perturb=perturb.__name__):
                first = perturb(ex, ey, 0.3, np.random.default_rng(1))
                repeated = perturb(ex, ey, 0.3, np.random.default_rng(1))
                different = perturb(ex, ey, 0.3, np.random.default_rng(2))
                for a, b, c in zip(first, repeated, different):
                    np.testing.assert_array_equal(a, b)
                    self.assertFalse(np.allclose(a, c))

    def test_ideal_metrics(self):
        self.assertTrue(math.isinf(psnr(self.i1, self.i1)))
        self.assertEqual(quality(self.i1, self.i1)["corr"], 1.0)

    def test_quality_keeps_intensities_above_one(self):
        reference = np.array([[0.5, 1.0, 1.5]])
        restored = np.array([[1.0, 2.0, 3.0]])
        channel = quality(reference, restored)
        frame = quality(reference, restored, peak=2.0)
        self.assertAlmostEqual(channel["mse"], 7 / 6)
        self.assertAlmostEqual(channel["corr"], 1.0)
        self.assertAlmostEqual(channel["psnr"], 10 * math.log10(6 / 7))
        self.assertAlmostEqual(frame["psnr"] - channel["psnr"], 20 * math.log10(2))

    def test_small_nonzero_error_has_finite_psnr(self):
        metrics = quality(self.i1, self.i1 + 1e-8, peak=2.0)
        self.assertGreater(metrics["mse"], 0)
        self.assertAlmostEqual(metrics["psnr"], 10 * math.log10(4 / metrics["mse"]))

    def test_constant_images_have_undefined_correlation(self):
        for intensity in (0.0, 0.1, 1.0):
            with self.subTest(intensity=intensity):
                image = np.full((16, 16), intensity)
                metrics = quality(image, image)
                self.assertEqual(metrics["mse"], 0.0)
                self.assertEqual(metrics["psnr"], math.inf)
                self.assertTrue(math.isnan(metrics["corr"]))
                self.assertFalse(recognized(metrics))
        metrics = quality(np.full((16, 16), 0.1), np.full((16, 16), 0.3))
        self.assertTrue(math.isnan(metrics["corr"]))

    def test_maximum_experiment_levels_with_black_and_white_images(self):
        for intensity in (0.0, 1.0):
            source = np.full((16, 16), intensity)
            ex, ey = encode(source, source)
            rng = np.random.default_rng(1)
            for name, (px, py) in (
                ("amplitude", amp_pert(ex, ey, 0.60, rng)),
                ("phase", phase_pert(ex, ey, math.pi, rng)),
                ("crosstalk", crosstalk(ex, ey, 0.60)),
                ("rotation", crosstalk_rotation(ex, ey, 0.60)),
            ):
                with self.subTest(intensity=intensity, perturbation=name):
                    for angle in (0, 45, 90):
                        frame = analyzer(px, py, angle)
                        self.assertTrue(np.all(np.isfinite(frame) & (frame >= 0)))
                        if intensity == 0:
                            np.testing.assert_array_equal(frame, source)
                    if name == "phase":
                        for angle in (0, 90):
                            np.testing.assert_allclose(analyzer(px, py, angle), source,
                                                       atol=1e-12, rtol=0)
                    if name == "crosstalk":
                        np.testing.assert_allclose(analyzer(px, py, 45), 5.12 * source,
                                                   atol=1e-12, rtol=0)


if __name__ == "__main__":
    unittest.main()
