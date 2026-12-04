import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "training"))

import family_holdout_eval as fh  # noqa: E402


class FakeDataset:
    def __init__(self, n):
        self.keys = [f"k{i}" for i in range(n)]

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        return i


class TestSplit(unittest.TestCase):
    def test_held_out_designs_never_enter_train_or_validation(self):
        ds = FakeDataset(30)
        for held in ({"k0", "k1", "k2"}, {"k29"}, {f"k{i}" for i in range(7)}):
            train, val = fh.split_indices(ds, held)
            used = {ds.keys[i] for i in train + val}
            self.assertFalse(used & held)
            self.assertFalse(set(train) & set(val))
            kept = 30 - len(held)
            self.assertEqual(len(train), int(kept * 0.7))
            self.assertEqual(len(val), int(kept * 0.15))


class TestDecision(unittest.TestCase):
    def test_needs_both_comparators_and_both_groups(self):
        better = {"blur": "Better", "linear": "Better"}
        fine = {"full": (1.0, 1.0), "coarse": (1.0, 2.0)}
        self.assertEqual(fh.decide(better, fine), (True, True, True))
        self.assertEqual(fh.decide({**better, "linear": "Indistinguishable"}, fine), (False, True, False))
        self.assertEqual(fh.decide(better, {**fine, "full": (1.26, 1.0)}), (True, False, False))
        self.assertTrue(fh.decide(better, {**fine, "full": (1.25, 1.0)})[1])


class TestPathOptions(unittest.TestCase):
    def test_defaults_are_the_original_paths(self):
        args = fh.parse_args(["--stage", "gate"])
        self.assertEqual(
            (args.data_dir, args.out, args.summary, args.report, args.shipped, args.readiness),
            (fh.DATA_DIR, fh.OUT, fh.SUMMARY, fh.REPORT, fh.SHIPPED, fh.READINESS),
        )

    def test_every_path_can_be_redirected(self):
        args = fh.parse_args(
            ["--stage", "gate", "--data-dir", "d", "--out", "o", "--summary", "s",
             "--report", "r", "--shipped", "c", "--readiness", ""]
        )
        self.assertEqual(
            (args.data_dir, args.out, args.summary, args.report, args.shipped, args.readiness),
            ("d", "o", "s", "r", "c", ""),
        )


if __name__ == "__main__":
    unittest.main()
