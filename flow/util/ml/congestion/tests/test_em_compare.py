import json
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.dont_write_bytecode = True
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "reliability"))

import em_compare  # noqa: E402
import em_core  # noqa: E402


def make_run(js, kind="wire", total=1.0, design="t/d", net="VDD", scale=1.0, geometry_key="g", name="run", net_type="power"):
    prefix = "w" if kind == "wire" else "v"
    units = {f"{prefix}{i}": {"kind": kind, "j": j, "layer": "metal1", "x": float(i), "y": 0.0} for i, j in enumerate(js)}
    return {"dir": f"/x/{name}", "design": design, "tag": "base", "net": net, "net_type": net_type, "activity_scale": scale,
            "total_current_a": total, "power_source": {"file": "power_report.txt", "digits": 9}, "geometry_key": geometry_key, "units": units, "checks": {"A1a": "pass", "A2": "pass"}}


TEN = [float(i) for i in range(1, 11)]


class TestPair(unittest.TestCase):
    def test_same_order_at_double_the_current(self):
        p = em_compare.compare_pair(make_run(TEN, total=1.0), make_run([2 * j for j in TEN], total=2.0), "wire")
        self.assertEqual(p["n_common"], 10)
        self.assertAlmostEqual(p["spearman"], 1.0)
        self.assertEqual(p["overlap_worst10"], 1.0)
        self.assertTrue(p["worst_same"])
        self.assertEqual(p["current_ratio"], 2.0)
        self.assertEqual((p["only_ref"], p["only_other"]), ([], []))

    def test_reversed_order(self):
        p = em_compare.compare_pair(make_run(TEN), make_run([11 - j for j in TEN]), "wire")
        self.assertAlmostEqual(p["spearman"], -1.0)
        self.assertEqual(p["overlap_worst10"], 0.0)
        self.assertFalse(p["worst_same"])

    def test_top_two_swapped(self):
        swapped = TEN[:8] + [10.0, 9.0]
        p = em_compare.compare_pair(make_run(TEN), make_run(swapped), "wire")
        self.assertAlmostEqual(p["spearman"], 1 - 6 * 2 / 990, places=9)
        self.assertAlmostEqual(p["spearman"], 0.98788, places=5)
        self.assertEqual(p["overlap_worst10"], 0.0)
        self.assertEqual((p["worst_ref"], p["worst_other"]), (["w9"], ["w8"]))
        self.assertFalse(p["worst_same"])

    def test_id_in_one_run_only_is_counted_and_left_out_of_rho(self):
        p = em_compare.compare_pair(make_run(TEN), make_run(TEN[:9]), "wire")
        self.assertEqual((p["n_common"], p["only_ref"], p["only_other"]), (9, ["w9"], []))
        self.assertAlmostEqual(p["spearman"], 1.0)
        q = em_compare.compare_pair(make_run(TEN[:9]), make_run(TEN), "wire")
        self.assertEqual((q["only_ref"], q["only_other"]), ([], ["w9"]))

    def test_three_way_tie_in_another_order_is_the_same_worst(self):
        ref = make_run([10.0, 10.0, 10.0, 5.0, 4.0])
        other = make_run([10.0 * (1 - 1e-12), 10.0, 10.0 * (1 - 1e-11), 3.0, 4.0])
        p = em_compare.compare_pair(ref, other, "wire")
        self.assertEqual(p["worst_ref"], ["w0", "w1", "w2"])
        self.assertTrue(p["worst_same"])
        different = make_run([10.0, 10.0, 9.0, 5.0, 4.0])
        self.assertFalse(em_compare.compare_pair(ref, different, "wire")["worst_same"])

    def test_one_common_id_has_no_spearman_and_a_constant_side_has_none(self):
        self.assertIsNone(em_compare.compare_pair(make_run([1.0]), make_run([2.0]), "wire")["spearman"])
        self.assertIsNone(em_compare.compare_pair(make_run([1.0, 1.0, 1.0]), make_run([1.0, 2.0, 3.0]), "wire")["spearman"])

    def test_kinds_are_kept_apart(self):
        ref = make_run(TEN)
        ref["units"].update(make_run([5.0, 1.0], kind="via")["units"])
        p = em_compare.compare_pair(ref, ref, "via")
        self.assertEqual((p["n_common"], p["worst_ref"]), (2, ["v0"]))


class TestComparable(unittest.TestCase):
    def test_same_run_setup_is_comparable(self):
        self.assertEqual(em_compare.comparable(make_run(TEN), make_run(TEN, scale=0.5)), (True, ""))

    def test_net_geometry_design_and_tag_each_break_comparability(self):
        ref = make_run(TEN)
        for other, word in ((make_run(TEN, net="VSS"), "net"), (make_run(TEN, geometry_key="h"), "power-grid geometry"),
                            (make_run(TEN, design="t/e"), "design")):
            ok, reason = em_compare.comparable(ref, other)
            self.assertFalse(ok)
            self.assertIn(word, reason)
        other = make_run(TEN)
        other["tag"] = "route"
        self.assertFalse(em_compare.comparable(ref, other)[0])


class TestSummary(unittest.TestCase):
    def test_rows_name_the_worst_unit_and_the_tie_size(self):
        run = make_run([3.0, 7.0, 7.0])
        run["units"].update(make_run([2.0, 9.0], kind="via")["units"])
        row = em_compare.summary_rows([run])[0]
        self.assertEqual((row["worst_wire_id"], row["worst_wire_j"], row["worst_wire_tied"]), ("w1", 7.0, 2))
        self.assertEqual((row["worst_via_id"], row["worst_via_j"], row["worst_via_tied"]), ("v1", 9.0, 1))
        self.assertEqual((row["A1a"], row["A2"], row["net"], row["scale"]), ("pass", "pass", "VDD", 1.0))

    def test_class_with_no_units_has_no_worst(self):
        row = em_compare.summary_rows([make_run(TEN)])[0]
        self.assertEqual((row["worst_via_id"], row["worst_via_j"], row["worst_via_tied"]), (None, None, 0))


class TestSentences(unittest.TestCase):
    def _sentences(self, ratio, scale=0.5, net_type="power"):
        ref = make_run(TEN, total=1.0, net_type=net_type)
        other = make_run(TEN, total=ratio, scale=scale, name="act0.5", net_type=net_type)
        return em_compare.pair_sentences(ref, other, {"wire": em_compare.compare_pair(ref, other, "wire")})

    def test_halved_activity_that_gave_62_percent_current(self):
        text = " ".join(self._sentences(0.62))
        self.assertIn("act0.5: input-port switching activity set to 0.5x the reference (clock activity and leakage unchanged); "
                      "total supply current changed to 0.62x.", text)
        self.assertIn("only the data switching on the input ports was scaled, so the rest of the load did not follow", text)
        self.assertNotIn("same factor", text)
        self.assertIn("Wire order agreement 1.000; worst 10% of wires in common 100%; worst wire unchanged.", text)

    def test_no_sentence_says_sequential_and_combinational_scale(self):
        for ratio in (0.505, 0.62):
            text = " ".join(self._sentences(ratio))
            self.assertNotIn("sequential and combinational", text)
            self.assertNotIn("act0.5: switching activity", text)

    def test_uniform_scaling_is_said_only_within_two_percent(self):
        self.assertIn("same factor as the input-port activity", " ".join(self._sentences(0.505)))
        self.assertNotIn("same factor", " ".join(self._sentences(0.55)))

    def test_different_power_files_are_said_in_the_pair_sentences(self):
        ref = make_run(TEN)
        other = make_run(TEN, scale=0.5, name="act0.5")
        other["power_source"] = {"file": "ir_report.txt", "digits": 2}
        text = " ".join(em_compare.pair_sentences(ref, other, {"wire": em_compare.compare_pair(ref, other, "wire")}))
        self.assertIn("takes total power from power_report.txt and this run from ir_report.txt", text)

    def _flip(self, ref_js, other_js):
        ref, other = make_run(ref_js), make_run(other_js, scale=0.5, name="act0.5", total=0.6)
        p = em_compare.compare_pair(ref, other, "wire")
        return p, " ".join(em_compare.pair_sentences(ref, other, {"wire": p}))

    def test_margin_to_the_next_distinct_unit_is_recorded_per_run(self):
        p, _ = self._flip([10.0, 9.97, 5.0], [9.97, 10.0, 5.0])
        self.assertAlmostEqual(p["margin_ref_pct"], 0.3, places=9)
        self.assertAlmostEqual(p["margin_other_pct"], 0.3, places=9)
        self.assertIsNone(em_compare.compare_pair(make_run([4.0, 4.0]), make_run([4.0, 4.0]), "wire")["margin_ref_pct"])

    def test_worst_unit_swapped_between_near_tied_groups_says_so_with_the_margin(self):
        p, text = self._flip([10.0, 9.97, 5.0], [9.97, 10.0, 5.0])
        self.assertFalse(p["worst_same"])
        self.assertIn("worst wire changed between two near-tied groups (margin 0.30%)", text)

    def test_a_clear_change_is_not_called_a_near_tie(self):
        p, text = self._flip([10.0, 8.0, 5.0], [8.0, 10.0, 5.0])
        self.assertFalse(p["worst_same"])
        self.assertIn("worst wire changed.", text)
        self.assertNotIn("near-tied", text)

    def test_an_unchanged_worst_unit_is_not_called_a_near_tie(self):
        _, text = self._flip([10.0, 9.97, 5.0], [10.0, 9.97, 5.0])
        self.assertIn("worst wire unchanged.", text)
        self.assertNotIn("near-tied", text)

    def test_ground_run_says_ground_return_current(self):
        self.assertIn("total ground return current changed", " ".join(self._sentences(0.62, net_type="ground")))


class TestFiles(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _dir(self, name, wire_x=0.0, scale=1.0, total=2.0, net="VDD"):
        d = os.path.join(self.tmp.name, name)
        os.makedirs(d)
        units = [{"id": f"w{i}", "kind": "wire", "layer": "metal1", "x": 1.0, "y": 2.0, "j_ma_cm2": float(i + 1)} for i in range(4)]
        ranking = {"design": {"total_current_a": total, "n_unmatched_rows": 0, "power_source": {"file": "power_report.txt", "digits": 9}}, "units": units,
                   "checks": [{"id": "A1a", "passed": True}, {"id": "A5", "passed": None, "status": "info"}],
                   "assumptions": {"top_layer": "metal4"}, "grid_rows": {"metal4": {"total": 2, "nonzero": 2}}}
        meta = {"design": "t/d", "tag": "base", "net": net, "activity_scale": scale}
        geometry = {"wires": [["metal1", wire_x, 0, 5, 1]], "vias": []}
        for fname, obj in (("ranking.json", ranking), ("meta.json", meta), ("geometry.json", geometry)):
            with open(os.path.join(d, fname), "w") as f:
                json.dump(obj, f)
        return d

    def test_load_run_reads_the_three_files(self):
        run = em_compare.load_run(self._dir("a", scale=0.5))
        self.assertEqual((run["design"], run["net"], run["activity_scale"], run["total_current_a"]), ("t/d", "VDD", 0.5, 2.0))
        self.assertEqual(run["units"]["w3"], {"kind": "wire", "j": 4.0, "layer": "metal1", "x": 1.0, "y": 2.0})
        self.assertEqual(run["checks"], {"A1a": "pass", "A5": "info"})

    def test_geometry_key_follows_the_geometry_only(self):
        a, b = em_compare.load_run(self._dir("a")), em_compare.load_run(self._dir("b", scale=2.0, total=9.0))
        c = em_compare.load_run(self._dir("c", wire_x=0.5))
        self.assertEqual(a["geometry_key"], b["geometry_key"])
        self.assertNotEqual(a["geometry_key"], c["geometry_key"])

    def test_report_lists_the_pair_the_skipped_run_and_stays_valid_json(self):
        dirs = [self._dir("a"), self._dir("b", scale=0.5, total=1.2), self._dir("c", net="VSS")]
        report = em_compare.build_compare(dirs)
        self.assertEqual(len(report["pairs"]), 1)
        self.assertEqual(report["pairs"][0]["classes"]["wire"]["current_ratio"], 0.6)
        self.assertEqual([s["dir"] for s in report["not_comparable"]], [dirs[2]])
        self.assertEqual(len(report["summary"]), 3)
        json.dumps(report, allow_nan=False)
        text = em_compare.build_html(report)
        self.assertIn("b: input-port switching activity set to 0.5x the reference (clock activity and leakage unchanged); total supply current changed to 0.60x.", text)
        self.assertIn("c was not compared with the reference: different net (VDD against VSS).", text)
        self.assertIn("does not stand for real workload activity", text)

    def test_no_activity_sentence_when_no_run_was_scaled(self):
        report = em_compare.build_compare([self._dir("a"), self._dir("b")])
        self.assertNotIn("real workload activity", em_compare.build_html(report))

    def test_output_inside_a_protected_folder_is_refused_from_any_working_directory(self):
        here = os.getcwd()
        self.addCleanup(os.chdir, here)
        flow = em_core.FLOW_DIR
        targets = [os.path.join(flow, "results", "nangate45", "gcd", "x"), os.path.join(flow, "platforms", "x"),
                   os.path.join(em_core.CONGESTION_DIR, "data"), os.path.join(em_core.CONGESTION_DIR, "checkpoints", "m.pt")]
        for cwd in (self.tmp.name, os.path.dirname(flow), flow):
            os.chdir(cwd)
            for target in targets:
                with self.assertRaises(SystemExit, msg=f"{target} from {cwd}"):
                    em_core.refuse_protected(target, "--out")
            em_core.refuse_protected(os.path.join(self.tmp.name, "out"), "--out")

    def test_a_symlink_into_a_protected_folder_is_refused(self):
        link = os.path.join(self.tmp.name, "link")
        os.symlink(os.path.join(em_core.FLOW_DIR, "results"), link)
        with self.assertRaises(SystemExit):
            em_core.refuse_protected(os.path.join(link, "x"), "--out")

    def test_the_compare_tool_uses_the_shared_guard(self):
        with mock.patch.object(sys, "argv", ["em_compare.py", "--dirs", "a", "--out", os.path.join(em_core.FLOW_DIR, "platforms", "x")]):
            with self.assertRaises(SystemExit) as cm:
                em_compare.main()
        self.assertIn("never writes to", str(cm.exception))

    def test_corrupt_meta_is_a_one_line_message_naming_the_file(self):
        d = self._dir("a")
        with open(os.path.join(d, "meta.json"), "w") as f:
            f.write("{not json")
        with self.assertRaises(SystemExit) as cm:
            em_compare.load_run(d)
        msg = str(cm.exception)
        self.assertIn(os.path.join(d, "meta.json"), msg)
        self.assertNotIn("\n", msg)


if __name__ == "__main__":
    unittest.main()
