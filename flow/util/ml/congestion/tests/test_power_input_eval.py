import os
import sys
import tempfile
import unittest

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "training"))

import power_input_eval as pie  # noqa: E402


class TestPowerChannels(unittest.TestCase):
    def setUp(self):
        self.power = np.random.default_rng(0).random((64, 64)).astype(np.float32)

    def test_channel_counts(self):
        self.assertEqual(pie.power_channels(self.power, "V1P").shape, (1, 64, 64))
        self.assertEqual(pie.power_channels(self.power, "V2P").shape, (5, 64, 64))
        self.assertEqual(pie.in_channels("V1P"), 6)
        self.assertEqual(pie.in_channels("V2P"), 26)

    def test_scaled_to_unit_range_and_scale_free(self):
        a = pie.power_channels(self.power, "V2P")
        self.assertAlmostEqual(float(a.min()), 0.0, places=6)
        self.assertAlmostEqual(float(a.max()), 1.0, places=6)
        np.testing.assert_allclose(a, pie.power_channels(self.power * 70.0, "V2P"), atol=1e-5)

    def test_flip_equivariant(self):
        a = pie.power_channels(self.power, "V2P")[:, ::-1, ::-1]
        b = pie.power_channels(self.power[::-1, ::-1].copy(), "V2P")
        np.testing.assert_allclose(a, b, atol=1e-5)

    def test_load_power_ignores_the_temperature_target(self):
        with tempfile.TemporaryDirectory() as d:
            np.savez(
                os.path.join(d, "x_y_base_thermal_labels.npz"),
                power_grid=self.power,
                thermal_map=np.full((64, 64), np.nan),
            )
            np.testing.assert_array_equal(pie.load_power("x_y_base", d), self.power)


class TestWiring(unittest.TestCase):
    def test_odb_path(self):
        self.assertEqual(pie.odb_for("asap7_aes_lvt_base"), "asap7/aes_lvt/base/3_place.odb")
        self.assertEqual(pie.odb_for("ihp-sg13g2_gcd_base"), "ihp-sg13g2/gcd/base/3_place.odb")

    def test_labels_do_not_claim_a_match(self):
        self.assertEqual(pie.q2_label("Indistinguishable"), "not shown to differ")
        self.assertEqual(pie.q2_label("Worse"), "network worse")
        self.assertEqual(pie.q1_label("Better"), "helps")
        self.assertEqual(pie.q1_label("Indistinguishable"), "no demonstrated effect")


class TestPathOptions(unittest.TestCase):
    def test_defaults_are_the_original_paths(self):
        args = pie.parse_args(["--stage", "analyze"])
        self.assertEqual(
            (args.data_dir, args.out, args.base_runs, args.symmetric, args.summary, args.report),
            (pie.DATA_DIR, pie.DEFAULT_OUT, pie.ine.DEFAULT_OUT, pie.se.DEFAULT_OUT, pie.SUMMARY, pie.REPORT),
        )

    def test_every_path_can_be_redirected(self):
        args = pie.parse_args(
            ["--stage", "analyze", "--data-dir", "d", "--out", "o", "--base-runs", "b",
             "--symmetric", "", "--summary", "s", "--report", "r"]
        )
        self.assertEqual(
            (args.data_dir, args.out, args.base_runs, args.symmetric, args.summary, args.report),
            ("d", "o", "b", "", "s", "r"),
        )


if __name__ == "__main__":
    unittest.main()
