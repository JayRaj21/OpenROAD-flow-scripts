import glob
import os
import sys
import tempfile
import unittest

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
for sub in ("training", "models", "loop", "data_collection"):
    sys.path.insert(0, os.path.join(_HERE, "..", sub))

import thermal_inputs as ti  # noqa: E402
from thermal_dataset import ThermalDataset  # noqa: E402

DATA = os.path.join(_HERE, "..", "data")


def _write_design(directory, name, rng):
    maps = {k: rng.random((64, 64)).astype(np.float32) for k in
            ("cell_density", "macro_density", "pin_density", "fanout_density")}
    np.savez(os.path.join(directory, f"{name}_features.npz"), **maps)
    np.savez(os.path.join(directory, f"{name}_thermal_labels.npz"), thermal_map=rng.random((64, 64)).astype(np.float32))
    np.savez(os.path.join(directory, f"{name}_power_estimate.npz"), power_estimate=rng.random((64, 64)).astype(np.float32))


class TestPowerInputs(unittest.TestCase):
    def test_channel_counts(self):
        x = np.random.default_rng(0).random((5, 64, 64)).astype(np.float32)
        self.assertEqual(ti.power_input(x, x[0]).shape, (ti.in_channels("power"), 64, 64))
        self.assertEqual(ti.in_channels("raw"), 5)
        with self.assertRaises(ValueError):
            ti.in_channels("nope")

    def test_flips_inputs_and_target_together_like_the_base_dataset(self):
        with tempfile.TemporaryDirectory() as d:
            _write_design(d, "a_b_base", np.random.default_rng(1))
            plain = ti.PowerThermalDataset(d, augment=False)[0]
            flipping = ti.PowerThermalDataset(d, augment=True)
            base = ThermalDataset(d, augment=True)
            for seed in range(8):
                torch.manual_seed(seed)
                item = flipping[0]
                torch.manual_seed(seed)
                expected_target = base[0]["thermal"]
                np.testing.assert_array_equal(item["thermal"].numpy(), expected_target.numpy())
                dims = [i for i in (1, 2) if not torch.equal(item["thermal"], plain["thermal"])
                        and torch.equal(torch.flip(plain["thermal"], dims=[i]), item["thermal"])]
                if torch.equal(torch.flip(plain["thermal"], dims=[1, 2]), item["thermal"]):
                    dims = [1, 2]
                want = torch.flip(plain["x"], dims=dims) if dims else plain["x"]
                torch.testing.assert_close(item["x"], want)

    def test_missing_estimate_is_a_clear_error(self):
        with self.assertRaises(SystemExit):
            ti.load_power_estimate("/nonexistent_power_estimate.npz")
        self.assertEqual(ti.power_path("d/x_features.npz"), "d/x_power_estimate.npz")


class TestGuards(unittest.TestCase):
    def test_checkpoint_dir_guard_does_not_depend_on_working_directory(self):
        import train_thermal

        standard = os.path.abspath(train_thermal._STANDARD_CHECKPOINT_DIR)
        before = os.getcwd()
        with tempfile.TemporaryDirectory() as elsewhere:
            os.chdir(elsewhere)
            try:
                with self.assertRaises(SystemExit):
                    train_thermal.check_checkpoint_dir(standard, "power")
            finally:
                os.chdir(before)

    def test_checkpoint_dir_guard_protects_the_other_kind_of_model(self):
        import train_thermal

        with tempfile.TemporaryDirectory() as d:
            train_thermal.check_checkpoint_dir(d, "power")  # empty folder is fine
            open(os.path.join(d, "thermal_best.pt"), "wb").close()  # no sidecar: a raw model
            train_thermal.check_checkpoint_dir(d, "raw")
            with self.assertRaises(SystemExit):
                train_thermal.check_checkpoint_dir(d, "power")
            with open(os.path.join(d, "thermal_best.pt.json"), "w") as f:
                f.write('{"inputs": "power"}')
            train_thermal.check_checkpoint_dir(d, "power")
            with self.assertRaises(SystemExit):
                train_thermal.check_checkpoint_dir(d, "raw")

    def test_power_argument(self):
        sys.path.insert(0, os.path.join(_HERE, "..", "inference"))
        from predict_thermal import check_power_argument

        check_power_argument("raw", "d/a_features.npz", None)
        check_power_argument("power", "d/a_features.npz", "e/a_power_estimate.npz")
        with self.assertRaises(SystemExit):
            check_power_argument("raw", "d/a_features.npz", "d/a_power_estimate.npz")
        with self.assertRaises(SystemExit):
            check_power_argument("power", "d/a_features.npz", "d/b_power_estimate.npz")


@unittest.skipUnless(glob.glob(os.path.join(DATA, "*_power_estimate.npz")), "real data not present")
class TestMatchesExperiment(unittest.TestCase):
    def test_every_design_matches_the_experiment_inputs_exactly(self):
        import power_input_eval as pie

        _, experiment = pie.load_datasets("V2P", DATA)
        production = ti.PowerThermalDataset(DATA, augment=False)
        self.assertEqual(list(experiment.keys), list(production.keys))
        for i, key in enumerate(production.keys):
            self.assertTrue(torch.equal(production[i]["x"], experiment[i]["x"]), key)

    def test_estimates_from_the_placement_match_the_label_files(self):
        for path in glob.glob(os.path.join(DATA, "*_power_estimate.npz")):
            labels = path.replace("_power_estimate.npz", "_thermal_labels.npz")
            with np.load(path) as a, np.load(labels) as b:
                np.testing.assert_array_equal(a["power_estimate"], b["power_grid"], err_msg=path)


if __name__ == "__main__":
    unittest.main()
