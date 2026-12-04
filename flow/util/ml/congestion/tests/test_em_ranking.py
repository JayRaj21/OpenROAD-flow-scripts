import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.dont_write_bytecode = True
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "reliability"))

import em_compare  # noqa: E402
import em_core  # noqa: E402
import em_overview  # noqa: E402
import em_ranking  # noqa: E402
import em_solve  # noqa: E402
import extract_em_segments  # noqa: E402

try:
    import scipy
except ImportError:
    scipy = None

GCD_DIR = os.path.join(_HERE, "..", "experiments", "em", "nangate45_gcd_base")
FLOW_DIR = os.path.abspath(os.path.join(_HERE, "..", "..", "..", ".."))
THICKNESS = {"metal1": 0.13, "metal2": 0.14}


def row(layer0, x0, y0, layer1, x1, y1, current):
    return {"layer0": layer0, "x0": x0, "y0": y0, "layer1": layer1, "x1": x1, "y1": y1, "current_a": current}


def geometry(wires=(), vias=()):
    return {"die": [0, 0, 20, 20], "wires": [list(w) for w in wires], "vias": list(vias), "pins": []}


RAIL = ["metal1", 0.0, 4.9, 10.0, 5.1]
VIA = {"name": "v", "x": 5.0, "y": 5.0, "n_cuts": 3, "cut_area_um2": 0.0147, "metals": ["metal1", "metal2"]}


class TestClassification(unittest.TestCase):
    def test_horizontal_row_gets_short_side_vertical_and_diagonal_are_pins(self):
        rows = [
            row("metal1", 1.0, 5.0, "metal1", 2.0, 5.0, 1e-6),
            row("metal1", 3.0, 4.95, "metal1", 3.0, 5.05, 1e-6),
            row("metal1", 4.0, 5.0, "metal1", 4.01, 5.05, 1e-6),
        ]
        out = em_core.build_segments(rows, geometry([RAIL]), THICKNESS)
        self.assertEqual(len(out["segments"]), 1)
        self.assertAlmostEqual(out["segments"][0]["width_um"], 0.2)
        self.assertEqual(out["segments"][0]["unit"], "w0")
        self.assertEqual(len(out["pin_connections"]), 2)
        self.assertEqual(out["unmatched"], [])

    def test_row_leaving_the_rectangle_is_a_pin_connection(self):
        out = em_core.build_segments([row("metal1", 9.0, 5.0, "metal1", 11.0, 5.0, 1e-6)], geometry([RAIL]), THICKNESS)
        self.assertEqual(len(out["pin_connections"]), 1)

    def test_zero_current_rows_dropped_but_grid_rows_counted(self):
        rows = [row("metal1", 1.0, 5.0, "metal1", 2.0, 5.0, 0.0), row("metal1", 1.0, 4.0, "metal1", 2.0, 4.1, 0.0)]
        out = em_core.build_segments(rows, geometry([RAIL]), THICKNESS)
        self.assertEqual((out["segments"], out["pin_connections"]), ([], []))
        self.assertEqual(out["grid_rows"], {"metal1": {"total": 1, "nonzero": 0}})

    def test_narrowest_rectangle_wins(self):
        wires = [RAIL, ["metal1", 0.0, 4.95, 10.0, 5.05]]
        out = em_core.build_segments([row("metal1", 1.0, 5.0, "metal1", 2.0, 5.0, 1e-6)], geometry(wires), THICKNESS)
        self.assertAlmostEqual(out["segments"][0]["width_um"], 0.1)
        self.assertEqual(out["segments"][0]["unit"], "w1")


class TestVias(unittest.TestCase):
    def test_area_and_offset_node_still_matches(self):
        out = em_core.build_segments([row("metal1", 4.685, 5.0, "metal2", 5.0, 5.0, 1e-5)], geometry(vias=[VIA]), THICKNESS)
        seg = out["segments"][0]
        self.assertEqual(seg["unit"], "v0")
        self.assertAlmostEqual(seg["area_um2"], 0.0147)
        self.assertEqual(out["unmatched"], [])

    def test_via_segment_sits_at_the_via_instance_not_the_row_midpoint(self):
        out = em_core.build_segments([row("metal1", 4.685, 5.0, "metal2", 5.0, 5.0, 1e-5)], geometry(vias=[VIA]), THICKNESS)
        seg = out["segments"][0]
        self.assertEqual((seg["x"], seg["y"]), (5.0, 5.0))
        self.assertNotAlmostEqual((4.685 + 5.0) / 2, seg["x"])

    def test_node_too_far_is_unmatched_and_second_claim_is_duplicate(self):
        far = row("metal1", 4.0, 5.0, "metal2", 4.1, 5.0, 1e-5)
        near = row("metal1", 5.0, 5.0, "metal2", 5.0, 5.0, 1e-5)
        out = em_core.build_segments([far, near, near], geometry(vias=[VIA]), THICKNESS)
        self.assertEqual(len(out["unmatched"]), 1)
        self.assertEqual(len(out["segments"]), 1)
        self.assertEqual(len(out["duplicate_via_rows"]), 1)


class TestSupplyCurrent(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _report(self, power, volts):
        path = os.path.join(self.tmp.name, "ir_report.txt")
        with open(path, "w") as f:
            f.write(f"Net : VSS\nTotal power      : {power} W\nSupply voltage   : {volts} V\n")
        return path

    def test_voltage_is_read_from_the_report_by_default(self):
        self.assertAlmostEqual(em_core.total_supply_current(self._report("3.41e-03", "1.10e+00")), 3.1e-3)

    def test_zero_volts_raises_unless_the_power_net_voltage_is_given(self):
        path = self._report("1.1e-3", "0.00e+00")
        with self.assertRaises(ValueError) as cm:
            em_core.total_supply_current(path)
        self.assertIn("supply voltage is 0 V; pass the power-net voltage", str(cm.exception))
        self.assertAlmostEqual(em_core.total_supply_current(path, supply_voltage=1.1), 1.0e-3)
        with self.assertRaises(ValueError):
            em_core.total_supply_current(path, supply_voltage=0.0)

    def test_given_voltage_overrides_the_report(self):
        self.assertAlmostEqual(em_core.total_supply_current(self._report("2.2e-3", "1.0e+00"), 1.1), 2.0e-3)


POWER_TABLE = (
    "Group                       Internal       Switching         Leakage           Total\n"
    "                               Power           Power           Power           Power (Watts)\n"
    "Sequential           4.925805843e-04 1.543675753e-04 2.764936198e-06 6.497130962e-04  19.1%\n"
    "Total                1.790366834e-03 1.595722744e-03 2.293151010e-05 {total}e-03 100.0%\n"
    "                               52.5%           46.8%            0.7%\n"
)


class TestTotalPower(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _write(self, name, text):
        with open(os.path.join(self.tmp.name, name), "w") as f:
            f.write(text)

    def test_the_nine_digit_table_is_preferred_over_the_rounded_line(self):
        self._write("ir_report.txt", "Total power      : 3.41e-03 W\n")
        self._write("power_report.txt", POWER_TABLE.format(total="3.409021068"))
        out = em_core.read_total_power(self.tmp.name)
        self.assertEqual((out["file"], out["digits"]), ("power_report.txt", 9))
        self.assertEqual(out["watts"], 3.409021068e-03)

    def test_without_the_table_the_rounded_line_is_used_and_recorded(self):
        self._write("ir_report.txt", "Total power      : 3.41e-03 W\n")
        out = em_core.read_total_power(self.tmp.name)
        self.assertEqual((out["file"], out["digits"], out["watts"]), ("ir_report.txt", 2, 3.41e-03))

    def test_a_table_without_a_total_row_fails_loudly(self):
        self._write("ir_report.txt", "Total power      : 3.41e-03 W\n")
        self._write("power_report.txt", "Group Internal\nSequential 1.0e-3 1.0e-3 1.0e-3 3.0e-3 19.1%\n")
        with self.assertRaises(ValueError) as cm:
            em_core.read_total_power(self.tmp.name)
        self.assertIn("no Total row", str(cm.exception))

    def test_load_design_uses_the_exact_power_and_ranking_records_the_file(self):
        with open(os.path.join(self.tmp.name, "tech.lef"), "w") as f:
            f.write("LAYER metal1\n  THICKNESS 0.13 ;\nEND metal1\n")
        self._write("em.rpt", "Node0 Layer,Node0 X location,Node0 Y location,Node1 Layer,Node1 X location,Node1 Y location,Current\n"
                    "metal1,1.0,5.0,metal1,2.0,5.0,1e-6\nmetal1,5.0,5.0,metal2,5.0,5.0,2e-5\n")
        self._write("ir_report.txt", "Total power      : 3.41e-03 W\nSupply voltage   : 1.10e+00 V\n")
        self._write("meta.json", json.dumps({"design": "t/d", "tag": "base", "net": "VDD", "tech_lef": os.path.join(self.tmp.name, "tech.lef")}))
        self._write("geometry.json", json.dumps(geometry([RAIL], [VIA])))
        rounded = em_core.load_design(self.tmp.name, ".")
        self.assertEqual(rounded["power_source"]["file"], "ir_report.txt")
        self.assertAlmostEqual(rounded["total_current_a"], 3.41e-03 / 1.1)
        self._write("power_report.txt", POWER_TABLE.format(total="3.409021068"))
        exact = em_core.load_design(self.tmp.name, ".")
        self.assertAlmostEqual(exact["total_current_a"], 3.409021068e-03 / 1.1, delta=1e-15)
        self.assertNotEqual(exact["total_current_a"], rounded["total_current_a"])
        self.assertEqual({k: exact["power_source"][k] for k in ("file", "digits")}, {"file": "power_report.txt", "digits": 9})
        result = em_ranking.rank(exact, np.zeros((64, 64)))
        self.assertEqual(result["design"]["power_source"]["file"], "power_report.txt")
        self.assertEqual(result["design"]["power_source"]["digits"], 9)
        a2 = {c["id"]: c for c in result["checks"]}["A2"]
        self.assertEqual((a2["passed"], em_ranking._status(a2)), (None, "not computed"))
        total = exact["total_current_a"]
        self._write("em.rpt", "Node0 Layer,Node0 X location,Node0 Y location,Node1 Layer,Node1 X location,Node1 Y location,Current\n"
                    f"metal1,1.0,5.0,metal1,2.0,5.0,1e-6\nmetal1,5.0,5.0,metal2,5.0,5.0,{total:.9e}\n")
        self._write("via_flow.csv", "layer0,x0,y0,layer1,x1,y1,down_a,r_ohm\n"
                    f"metal1,5.0000,5.0000,metal2,5.0000,5.0000,{total:.9e},1.0\n")
        self._write("solve.json", json.dumps({"load_polarity": "draw", "source_layers": ["metal2"], "load_layers": ["metal1"],
                                              "load_sum_a": total}))
        solved = em_core.load_design(self.tmp.name, ".")
        self.assertEqual((solved["solve_agreement"]["n_unmatched"], solved["solve_agreement"]["n_multi"]), (0, 0))
        self.assertEqual(solved["solve_meta"]["load_polarity"], "draw")
        a2 = {c["id"]: c for c in em_ranking.rank(solved, np.zeros((64, 64)))["checks"]}["A2"]
        self.assertTrue(a2["passed"])
        self.assertIn("A2 uses the total power from power_report.txt (9 digits after the decimal point)", a2["detail"])

    def test_a_corrupt_meta_is_a_one_line_message_naming_the_file(self):
        self._write("meta.json", "{broken")
        self._write("geometry.json", "{}")
        with self.assertRaises(SystemExit) as cm:
            em_core.load_design(self.tmp.name, ".")
        msg = str(cm.exception)
        self.assertIn(os.path.join(self.tmp.name, "meta.json"), msg)
        self.assertNotIn("\n", msg)


class TestLoadDesignGround(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name
        self.lef = os.path.join(self.dir, "tech.lef")
        with open(self.lef, "w") as f:
            f.write("LAYER metal1\n  THICKNESS 0.13 ;\nEND metal1\n")
        with open(os.path.join(self.dir, "em.rpt"), "w") as f:
            f.write("Node0 Layer,Node0 X location,Node0 Y location,Node1 Layer,Node1 X location,Node1 Y location,Current\n"
                    "metal1,1.0,5.0,metal1,2.0,5.0,1e-6\n")
        with open(os.path.join(self.dir, "ir_report.txt"), "w") as f:
            f.write("Total power      : 1.10e-03 W\nSupply voltage   : 0.00e+00 V\n")

    def _write(self, meta, sig_type):
        meta = dict(meta, design="t/d", tag="base", tech_lef=self.lef)
        with open(os.path.join(self.dir, "meta.json"), "w") as f:
            json.dump(meta, f)
        geo = geometry([RAIL])
        geo["sig_type"] = sig_type
        with open(os.path.join(self.dir, "geometry.json"), "w") as f:
            json.dump(geo, f)

    def test_ground_net_uses_the_supply_voltage_from_meta(self):
        self._write({"net": "VSS", "net_type": "ground", "supply_voltage": 1.1}, "GROUND")
        self.assertAlmostEqual(em_core.load_design(self.dir, ".")["total_current_a"], 1.0e-3)

    def test_ground_net_without_supply_voltage_fails_loudly(self):
        self._write({"net": "VSS", "net_type": "ground"}, "GROUND")
        with self.assertRaises(ValueError):
            em_core.load_design(self.dir, ".")

    def test_database_net_type_must_agree_with_meta(self):
        self._write({"net": "VSS", "net_type": "ground", "supply_voltage": 1.1}, "POWER")
        with self.assertRaises(ValueError) as cm:
            em_core.load_design(self.dir, ".")
        self.assertIn("POWER in the database", str(cm.exception))
        self._write({"net": "VDD", "voltage": 1.1}, "GROUND")
        with self.assertRaises(ValueError):
            em_core.load_design(self.dir, ".")

    def test_power_net_keeps_the_report_voltage_even_when_meta_has_a_supply_voltage(self):
        with open(os.path.join(self.dir, "ir_report.txt"), "w") as f:
            f.write("Total power      : 2.00e-03 W\nSupply voltage   : 1.00e+00 V\n")
        self._write({"net": "VDD", "net_type": "power", "supply_voltage": 1.1}, "POWER")
        self.assertAlmostEqual(em_core.load_design(self.dir, ".")["total_current_a"], 2.0e-3)


class TestZeroThreshold(unittest.TestCase):
    def test_relative_threshold_with_a_floor(self):
        self.assertAlmostEqual(em_core.zero_current_threshold(0.03), 3e-11, delta=1e-20)
        self.assertEqual(em_core.zero_current_threshold(1e-9), 1e-15)
        self.assertEqual(em_core.zero_current_threshold(0.0), 1e-15)

    def test_rows_below_the_threshold_are_no_current(self):
        rows = [row("metal1", 1.0, 5.0, "metal1", 2.0, 5.0, 1e-12), row("metal1", 3.0, 5.0, "metal1", 4.0, 5.0, 1e-9)]
        loose = em_core.build_segments(rows, geometry([RAIL]), THICKNESS)
        self.assertEqual(loose["grid_rows"]["metal1"], {"total": 2, "nonzero": 2})
        tight = em_core.build_segments(rows, geometry([RAIL]), THICKNESS, em_core.zero_current_threshold(0.03))
        self.assertEqual(tight["grid_rows"]["metal1"], {"total": 2, "nonzero": 1})
        self.assertEqual(len(tight["segments"]), 1)


class TestPhysics(unittest.TestCase):
    def test_current_density_units_1e6_amp_over_0p01_um2_is_0p01_ma_cm2(self):
        out = em_core.build_segments([row("metal1", 1.0, 0.05, "metal1", 2.0, 0.05, 1e-6)], geometry([["metal1", 0, 0, 10, 0.1]]), {"metal1": 0.1})
        self.assertAlmostEqual(out["segments"][0]["j_ma_cm2"], 0.01, delta=1e-12)

    def test_log_life_halves_the_life_for_the_calibrated_activation_energy(self):
        ea = em_core.BOLTZMANN_EV * math.log(2) / (1 / 378.15 - 1 / 388.15)
        self.assertAlmostEqual(ea, 0.8767, places=3)
        self.assertAlmostEqual(math.exp(em_core.log_life(1.0, 115, 1, ea) - em_core.log_life(1.0, 105, 1, ea)), 0.5, delta=1e-9)
        self.assertAlmostEqual(math.exp(em_core.log_life(2.0, 105, 2, 0.9) - em_core.log_life(1.0, 105, 2, 0.9)), 0.25, delta=1e-9)

    def test_hotter_metal_lives_shorter_and_higher_current_lives_shorter(self):
        self.assertLess(em_core.log_life(1.0, 125, 1, 0.9), em_core.log_life(1.0, 105, 1, 0.9))
        self.assertLess(em_core.log_life(2.0, 105, 1, 0.9), em_core.log_life(1.0, 105, 1, 0.9))

    def test_spearman_and_overlap(self):
        self.assertAlmostEqual(em_core.spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertAlmostEqual(em_core.spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)
        self.assertAlmostEqual(em_core.spearman([1, 1, 2], [1, 1, 2]), 1.0)
        self.assertTrue(math.isnan(em_core.spearman([1, 1, 1], [1, 2, 3])))
        self.assertAlmostEqual(em_core.worst_overlap([4, 3, 2, 1], [4, 1, 2, 3], frac=0.5), 0.5)
        self.assertAlmostEqual(em_core.worst_overlap([1, 2, 3], [3, 2, 1], frac=0.1), 0.0)

    def test_temperature_lookup_clips_to_the_grid(self):
        pattern = np.zeros((64, 64))
        pattern[0, 0], pattern[63, 63] = 0.0, 1.0
        t = em_core.temperature_at([0.0, 20.0, 25.0], [0.0, 20.0, -3.0], [0, 0, 20, 20], pattern, 105, 10)
        np.testing.assert_allclose(t, [105, 115, 105])

    def test_temperature_lookup_uses_row_for_y_and_column_for_x(self):
        pattern = np.zeros((64, 64))
        pattern[50, 10] = 1.0
        x, y = 10.5 / 64 * 20, 50.5 / 64 * 10
        t = em_core.temperature_at([x, y], [y, x], [0, 0, 20, 10], pattern, 105, 10)
        self.assertAlmostEqual(t[0], 115.0)
        self.assertAlmostEqual(t[1], 105.0)

    def test_hotspot_grid_follows_the_thermal_label_rule(self):
        self.assertEqual(em_core.hotspot_grid([0, 0, 36.725, 36.725], 64), 8)
        self.assertEqual(em_core.hotspot_grid([0, 0, 240, 300], 64), 48)
        self.assertEqual(em_core.hotspot_grid([0, 0, 400, 400], 64), 64)
        self.assertEqual(em_core.hotspot_grid([0, 0, 9, 9], 64), 8)


def synthetic_design():
    wires = [["metal1", 0, 4.9, 10, 5.1], ["metal1", 0, 9.9, 10, 10.1], ["metal1", 0, 14.9, 10, 15.1]]
    rows = [
        row("metal1", 1.0, 5.0, "metal1", 2.0, 5.0, 4e-6),
        row("metal1", 8.0, 5.0, "metal1", 9.0, 5.0, 1e-6),
        row("metal1", 1.0, 10.0, "metal1", 2.0, 10.0, 3e-6),
        row("metal1", 1.0, 15.0, "metal1", 2.0, 15.0, 2e-6),
        row("metal1", 5.0, 5.0, "metal2", 5.0, 5.0, 2e-5),
    ]
    geo = geometry(wires, [VIA])
    built = em_core.build_segments(rows, geo, THICKNESS)
    return {
        "meta": {"design": "t/d", "tag": "base", "net": "VDD"}, "geometry": geo, "segments": built["segments"],
        "power_source": {"file": "power_report.txt", "digits": 9, "watts": 1.1e-4},
        "n_rows": len(rows), "n_nonzero": len(rows), "total_current_a": 1e-4, "zero_current_a": 1e-13, "unmatched": [],
        "bump": None, "grid_rows": built["grid_rows"], "pin_stats": {"count": 0, "sum_a": 0.0, "max_a": 0.0, "max_pin_layer_a": 0.0},
        "via_match": {"n_via_rows": 1, "matched_current_share": 1.0, "duplicate_rows": 0},
        "conservation": [{"pair": "metal1-metal2", "sum_a": 1e-4, "ratio": 1.0}],
    }


class TestRank(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design = synthetic_design()
        cls.pattern = np.zeros((64, 64))
        cls.pattern[:, 32:] = 1.0
        cls.result = em_ranking.rank(cls.design, cls.pattern)

    def test_scenario_count_and_keys(self):
        sc = self.result["scenarios"]
        self.assertEqual(len(sc), 25)
        self.assertEqual(sc[0]["dt_c"], 0)
        self.assertEqual(sum(s["dt_c"] > 0 for s in sc), 24)
        for s in sc:
            self.assertEqual(set(s), {"dt_c", "ea_ev", "n", "classes"})
            for c in s["classes"].values():
                self.assertEqual(set(c), {"spearman", "overlap", "worst_id", "t_min_c", "t_max_c", "ratios", "changed"})
        for key in ("units", "checks", "answers", "assumptions", "pin_stats", "layers", "grid_rows"):
            self.assertIn(key, self.result)
        self.assertEqual(self.result["assumptions"]["top_layer"], "metal1")
        self.assertEqual(self.result["assumptions"]["hotspot_grid"], 8)

    def test_unit_is_ranked_by_its_worst_piece_not_its_mildest(self):
        wires = [u for u in self.result["units"] if u["kind"] == "wire"]
        self.assertEqual([u["id"] for u in wires], ["w0", "w1", "w2"])
        self.assertAlmostEqual(wires[0]["current_a"], 4e-6)
        self.assertEqual(self.result["scenarios"][0]["classes"]["wire"]["worst_id"], "w0")

    def test_unit_min_takes_the_shortest_life_of_its_pieces(self):
        out = em_ranking._unit_min(np.array([3.0, 1.0, 2.0, 5.0]), np.array([0, 0, 1, 1]), 2)
        np.testing.assert_allclose(out, [1.0, 2.0])

    def test_uniform_temperature_order_matches_current_density_order(self):
        c = self.result["scenarios"][0]["classes"]["wire"]
        self.assertAlmostEqual(c["spearman"], 1.0)
        self.assertEqual(c["overlap"], 1.0)

    def test_hot_piece_with_equal_current_density_is_the_worst_in_a_temperature_scenario(self):
        design = synthetic_design()
        design["segments"] = [s for s in design["segments"] if s["kind"] == "wire" and s["unit"] != "w0"]
        design["segments"][0] = dict(design["segments"][0], x=1.5, j_ma_cm2=1.0, unit="w1")
        design["segments"][1] = dict(design["segments"][1], x=15.0, j_ma_cm2=1.0, unit="w2")
        data = em_ranking._class_data(design, "wire")
        j_unit = np.array([1.0, 1.0])
        hot = em_ranking._scenario(design, data, self.pattern, 105, 20, 0.9, 1, j_unit)
        self.assertEqual(hot["worst_id"], "w2")
        self.assertAlmostEqual(hot["t_max_c"], 125.0)

    def test_scenario_spearman_is_positive_when_temperature_changes_nothing(self):
        data = em_ranking._class_data(self.design, "wire")
        j_unit = np.array([data["segs"][k]["j_ma_cm2"] for k in data["worst"]])
        flat = em_ranking._scenario(self.design, data, np.zeros((64, 64)), 105, 20, 0.9, 1, j_unit)
        self.assertAlmostEqual(flat["spearman"], 1.0)

    def test_via_is_placed_at_the_instance(self):
        via = next(u for u in self.result["units"] if u["kind"] == "via")
        self.assertEqual((via["x"], via["y"]), (5.0, 5.0))

    def test_html_renders_without_the_node_balance_column(self):
        text = em_ranking.build_html(self.result)
        self.assertIn("<html", text)
        self.assertNotIn("confirmed by node balance", text)
        self.assertNotIn("not confirmed", text)


def _pair(pair="a-b", ratio=1.0, unknown=0.0, n_reverse=0, reverse_share=0.0, abs_ratio=None, applicable=True):
    return {"pair": pair, "net_a": ratio, "ratio": ratio, "lo": ratio - unknown, "hi": ratio + unknown,
            "n_undetermined": 1 if unknown else 0, "undetermined_a": unknown, "n_reverse": n_reverse, "reverse_a": reverse_share,
            "reverse_share": reverse_share, "abs_ratio": ratio + 2 * reverse_share if abs_ratio is None else abs_ratio,
            "applicable": applicable}


def _solve(load_sum_a=1e-3, polarity="draw", sources=("metal7",), loads=("metal1",)):
    return {"load_sum_a": load_sum_a, "load_polarity": polarity, "source_layers": list(sources), "load_layers": list(loads)}


def _result(grid_rows=None, die=(0, 0, 36.7, 36.7), bump=None, pin_a=1e-6, wire_a=1e-5, name="nangate45/gcd", net="VDD",
            net_type="power", scale=1.0, command=None, supply_pins=None, supply="design", pins_removed=None, sources=None,
            ir_summary=None, vsrc_points=None, signed="pass", solve="match", worst=0.002):
    if signed == "pass":
        signed = [_pair()]
    if solve == "match":
        solve = None if signed is None else _solve()
    unit = {"id": "w0", "kind": "wire", "layer": "metal1", "rank": 1, "x": 1.0, "y": 2.0, "j_ma_cm2": 0.1, "current_a": 1e-5,
            "share": 0.05}
    scen = {"dt_c": 5, "ea_ev": 0.7, "n": 1, "classes": {"wire": {"changed": False}}}
    return {
        "units": [unit], "classes": ["wire"], "grid_rows": grid_rows or {"metal4": {"total": 11, "nonzero": 11}}, "scenarios": [scen],
        "pin_stats": {"count": 2, "max_a": pin_a, "sum_a": 2e-6, "max_pin_layer_a": pin_a}, "pin_count_share": 0.1,
        "max_wire_pin_layer_a": wire_a,
        "checks": [], "design": {"die_um": list(die), "n_nonzero_rows": 100, "n_unmatched_rows": 0, "name": name, "net": net,
                   "net_type": net_type, "activity_scale": scale, "activity_command": command, "supply": supply,
                   "pins_removed": pins_removed, "vsrc_points_um": vsrc_points, "total_current_a": 1e-3,
                   "power_source": {"file": "power_report.txt", "digits": 9}},
        "via_match": {"matched_current_share": 1.0, "duplicate_rows": 0}, "conservation": [{"pair": "a-b", "ratio": 1.0}],
        "pin_current_share": 0.5,
        "_signed": signed, "_agreement": None if signed is None else {"worst_rel": worst, "n_unmatched": 0, "floor_a": 1e-7},
        "_solve_meta": solve,
        "assumptions": {"bump": bump, "sources": sources, "ir_summary": ir_summary, "label_flat": False, "top_layer": "metal4", "zero_current_a": 3e-12, "hotspot_grid": 8,
                        "pattern_cells": [64, 64],
                        "supply_pins": supply_pins or {"pins": [], "n_top_wires": 11, "n_top_wires_overlapped": 0}},
    }


BUMP = {"x_pitch_um": 140.0, "y_pitch_um": 140.0, "size_um": 70.0}


class TestAnswers(unittest.TestCase):
    def test_no_current_sentence_only_when_every_grid_row_is_zero(self):
        zero = em_ranking.build_answers(_result({"metal4": {"total": 11, "nonzero": 0}}))
        self.assertTrue(any("No current flows along metal4" in s for s in zero))
        some = em_ranking.build_answers(_result({"metal4": {"total": 11, "nonzero": 1}}))
        self.assertFalse(any("No current flows" in s for s in some))

    def test_tiny_die_sentence_only_below_100_um(self):
        self.assertTrue(any("not measured here" in s and "what-if" in s for s in em_ranking.build_answers(_result())))
        self.assertFalse(any("what-if" in s for s in em_ranking.build_answers(_result(die=(0, 0, 240, 240)))))

    def test_headline_names_the_pin_link_share(self):
        text = em_ranking.build_answers(_result(pin_a=8.2e-6, wire_a=1e-5))[0]
        self.assertIn("most stressed power-grid wire piece found in the grid", text)
        self.assertNotIn("pin link", text)

    def test_pin_metal_sentence_always_prints_the_percentage(self):
        for pin_a, pct in ((8e-6, "80%"), (4e-6, "40%"), (9.5e-6, "95%"), (2e-5, "200%")):
            out = em_ranking.build_answers(_result(pin_a=pin_a))
            want = (f"The largest short link inside cell power-pin metal in em.rpt carries {pct} of the current of the largest "
                    "metal1 wire piece; cell-pin metal is not ranked.")
            self.assertIn(want, out)
            self.assertFalse(any("nearly as much" in s for s in out))

    def test_pin_metal_sentence_is_left_out_without_a_ranked_pin_layer_wire(self):
        out = em_ranking.build_answers(_result(wire_a=0.0))
        self.assertFalse(any("largest short link" in s for s in out))

    def test_pin_caution_only_when_ratio_above_one(self):
        self.assertFalse(any("inside a cell" in s for s in em_ranking.build_answers(_result(pin_a=9e-6))))
        self.assertTrue(any("inside a cell" in s for s in em_ranking.build_answers(_result(pin_a=2e-5))))

    def test_activity_sentence_names_the_clock_constraints(self):
        out = em_ranking.build_answers(_result())
        self.assertTrue(any("clock constraints (6_final.sdc)" in s for s in out))
        self.assertFalse(any("default power estimate" in s for s in out))

    def test_no_answer_claims_inconsistent_currents_or_unreliable_order(self):
        text = " ".join(em_ranking.build_answers(_result()))
        for phrase in ("not confirmed", "not reliable", "inconsistent", "A5"):
            self.assertNotIn(phrase, text)

    def test_pin_link_answer_carries_the_caveat(self):
        out = em_ranking.build_answers(_result())
        self.assertTrue(any("counts em.rpt rows only" in s and "not in em.rpt" in s and "111% on gcd" in s for s in out))


GCD_VDD_ANSWERS = [
    "The most stressed power-grid wire piece found in the grid is on metal1 at (x=1.00, y=2.00) um: 0.1 MA/cm², carrying 1e-05 A "
    "(5.00% of the total supply current).",
    "The largest short link inside cell power-pin metal in em.rpt carries 10% of the current of the largest metal1 wire piece; "
    "cell-pin metal is not ranked.",
    "2 short links inside cell power-pin metal (10.0% of current-carrying rows) are left out of the ranking; the largest carries "
    "1e-06 A. This counts em.rpt rows only: the grid-to-cell-pin links are not in em.rpt, and an independent netlist solve found "
    "the largest of them carries about as much current as the largest metal1 wire piece (reviewer's one-off check: 111% on gcd, "
    "99.9% on ibex), so cell-pin metal may be as stressed as the headline wire piece and is not ranked.",
    "PDNSim reported no bump pattern, and which nodes are its supply points is not identified from the files. This is PDNSim's "
    "supply model, not a real pad or bump layout.",
    "Loads come from OpenROAD's power report with the design's clock constraints (6_final.sdc) and default switching activity; "
    "no simulated activity.",
    "This die is 36.7 um across, so the temperature spread across it is not measured here; the 5 to 40 °C rows are what-if "
    "scenarios.",
    "The worst wire stays the same in 1 of 1 temperature scenarios; it never changes in the tested range.",
    "Ranking order does not depend on n at uniform temperature.",
]


class TestWording(unittest.TestCase):
    def test_gcd_vdd_answers_are_unchanged(self):
        self.assertEqual(em_ranking.build_answers(_result()), GCD_VDD_ANSWERS)

    def test_gcd_vdd_check_text_keeps_supply_wording(self):
        checks = {c["id"]: c for c in em_ranking.build_checks(_result())}
        self.assertEqual(checks["A2"]["title"], "Signed via current through each layer pair equals the supply current")
        self.assertEqual(checks["A2"]["detail"], (
            "a-b: signed sum 1.0000 (between 1.0000 and 1.0000); 0 vias carry current against the downward direction, 0.00% of the "
            "supply current; 0 vias of unknown direction carrying 0 A. Each signed sum is divided by the supply current and must "
            "lie within 1 +/- 0.01. Largest difference between em.rpt's via currents and the solve, over vias above 1e-07 A: 0.20% "
            "(limit 5%); 0 via rows were not found in the solve. No via carries current against the downward direction. This "
            "compares per layer pair totals and uses directions from PDNSim's own circuit, so it is not independent of PDNSim and "
            "does not check the supply model, pin links or wires. A2 uses the total power from power_report.txt (9 digits after the decimal point)."))
        self.assertEqual(checks["A2u"]["detail"], "a-b: 1.0000 (sum of via current without sign / supply current).")
        self.assertNotIn("not checked for", checks["A5"]["detail"] + checks["A1b"]["detail"])

    def _ground(self, **kw):
        return _result(net="VSS", net_type="ground", **kw)

    def test_ground_run_names_no_vdd_outside_the_scoped_reviewer_sentences(self):
        r = self._ground(bump=BUMP)
        for text in em_ranking.build_answers(r) + [em_ranking.supply_sentence(r)]:
            if "VDD" in text:
                self.assertIn("not checked for nangate45/gcd VSS", text)
                self.assertIn("measured on VDD of nangate45 gcd and ibex only", text)
        text = " ".join(em_ranking.build_answers(r))
        self.assertNotIn("the supply", text.replace("PDNSim's supply model", ""))
        self.assertNotIn("supply current", text)
        self.assertIn("ground return current", text)

    def test_ground_checks_use_ground_words_and_scope_the_reviewer_notes(self):
        checks = {c["id"]: c for c in em_ranking.build_checks(self._ground())}
        self.assertEqual(checks["A2"]["title"], "Signed via current through each layer pair equals the ground return current")
        self.assertIn("(VDD's total current, power / 1.1 V)", checks["A2"]["detail"])
        self.assertIn("No via carries current against the upward direction.", checks["A2"]["detail"])
        self.assertNotIn("supply current", checks["A2"]["detail"])
        self.assertIn("not checked for nangate45/gcd VSS", checks["A1b"]["detail"])
        self.assertIn("covered VDD of nangate45 gcd and ibex only; for this run", checks["A5"]["detail"])
        self.assertEqual(checks["A5"]["status"], "info")
        self.assertIn("111% on gcd, 99.9% on ibex", checks["A1b"]["detail"])

    def test_other_design_vdd_also_gets_the_scope_sentence(self):
        r = _result(name="nangate45/swerv")
        self.assertIn("covered VDD of nangate45 gcd and ibex only; for this run", {c["id"]: c for c in em_ranking.build_checks(r)}["A5"]["detail"])
        self.assertTrue(any("not checked for nangate45/swerv VDD" in s for s in em_ranking.build_answers(r)))

    def test_ground_supply_sentence_says_ground_and_leaves(self):
        dead = {"metal4": {"total": 11, "nonzero": 0}}
        text = em_ranking.supply_sentence(self._ground(grid_rows=dead, bump=BUMP))
        self.assertIn("PDNSim tied every metal4 node to ground (consistent with", text)
        self.assertIn("current leaves through the vias below it", text)
        self.assertNotIn("enters", text)
        text = em_ranking.supply_sentence(self._ground(grid_rows=dead))
        self.assertIn("PDNSim ties metal4 to ground. metal4 carries no current; current leaves through the vias below it", text)
        self.assertIn("so current leaves metal4 only near the bumps", em_ranking.supply_sentence(self._ground(die=(0, 0, 400, 400), bump=BUMP)))
        self.assertIn("ground reaches the whole die", em_ranking.supply_sentence(self._ground(bump={"x_pitch_um": 1, "y_pitch_um": 1, "size_um": 70.0})))

    def test_ground_html_names_the_net_and_the_ground_grid(self):
        r = em_ranking.rank(synthetic_design(), np.zeros((64, 64)))
        r["design"].update(net="VSS", net_type="ground")
        text = em_ranking.build_html(r)
        self.assertIn("t/d, VSS</h1>", text)
        self.assertIn("ranking of the VSS ground grid", text)
        self.assertIn("Only the VSS (ground) net is analysed, not the power net.", text)
        self.assertIn("Share of total ground return current (%)", text)
        self.assertNotIn("not the ground net", text)

    def test_power_html_keeps_its_wording(self):
        text = em_ranking.build_html(em_ranking.rank(synthetic_design(), np.zeros((64, 64))))
        self.assertIn("ranking of the VDD power grid", text)
        self.assertIn("Only the VDD net is analysed, not the ground net.", text)
        self.assertIn("Share of total supply current (%)", text)

    def test_scaled_run_says_so_in_answers_and_limits(self):
        cmd = "set_power_activity -input -activity 0.05 -duty 0.5"
        r = _result(scale=0.5, command=cmd)
        answers = em_ranking.build_answers(r)
        self.assertTrue(any("switching activity set to 0.5x the default (" + cmd + ")" in s for s in answers))
        self.assertFalse(any("and default switching activity" in s for s in answers))
        self.assertTrue(any("not checked for nangate45/gcd VDD at 0.5x activity" in s for s in answers))
        design = synthetic_design()
        design["meta"].update(activity_scale=0.5, activity_command=cmd)
        text = em_ranking.build_html(em_ranking.rank(design, np.zeros((64, 64))))
        self.assertIn("0.5x the default", text)
        self.assertNotIn("and default switching activity", text)

    def test_activity_wording_names_the_input_ports_and_what_stays_fixed(self):
        cmd = "set_power_activity -input -activity 0.05 -duty 0.5"
        want = f"input-port switching activity set to 0.5x the default ({cmd}); clock activity and leakage are unchanged"
        self.assertTrue(any(want in s for s in em_ranking.build_answers(_result(scale=0.5, command=cmd))))
        design = synthetic_design()
        design["meta"].update(activity_scale=0.5, activity_command=cmd)
        html = em_ranking.build_html(em_ranking.rank(design, np.zeros((64, 64))))
        self.assertIn(want, html)
        for text in (html, " ".join(em_ranking.build_answers(_result(scale=0.5, command=cmd)))):
            self.assertNotIn("sequential and combinational", text)
        self.assertNotIn("0.5x the default", em_ranking.build_html(em_ranking.rank(synthetic_design(), np.zeros((64, 64)))))

    def test_balance_note_follows_the_direction_of_the_load_current(self):
        power = {c["id"]: c for c in em_ranking.build_checks(_result())}["A5"]["detail"]
        ground = {c["id"]: c for c in em_ranking.build_checks(self._ground())}["A5"]["detail"]
        self.assertIn("through which every load current leaves the grid", power)
        self.assertIn("through which every load current enters the grid", ground)
        self.assertNotIn("leaves", ground)
        self.assertNotIn("enters", power)

    def test_a1c_names_the_current_it_is_a_ratio_of(self):
        power = {c["id"]: c for c in em_ranking.build_checks(_result())}["A1c"]["detail"]
        ground = {c["id"]: c for c in em_ranking.build_checks(self._ground())}["A1c"]["detail"]
        self.assertIn("50.0% of the supply current (", power)
        self.assertIn("not a share of the supply current", power)
        self.assertIn("50.0% of the ground return current (", ground)
        self.assertIn("not a share of the ground return current", ground)
        for text in (power, ground):
            self.assertNotIn("not a share of ground", text)
            self.assertNotIn("not a share of the supply)", text)

    def test_headline_and_heading_name_the_grid_of_the_net(self):
        ground = em_ranking.build_answers(self._ground())[0]
        self.assertIn("most stressed ground-grid wire piece", ground)
        self.assertNotIn("power-grid", ground)
        self.assertIn("most stressed power-grid wire piece", em_ranking.build_answers(_result())[0])
        design = synthetic_design()
        design["meta"].update(net="VSS", net_type="ground")
        html = em_ranking.build_html(em_ranking.rank(design, np.zeros((64, 64))))
        self.assertIn("Which ground wires and vias wear out first?", html)
        self.assertNotIn("Which power wires", html)
        power_html = em_ranking.build_html(em_ranking.rank(synthetic_design(), np.zeros((64, 64))))
        self.assertIn("Which power wires and vias wear out first?", power_html)

    def test_rank_copies_net_type_and_scale_into_the_design(self):
        design = synthetic_design()
        self.assertEqual(em_ranking.rank(design, np.zeros((64, 64)))["design"]["net_type"], "power")
        design["meta"].update(net_type="ground", activity_scale=2.0, activity_command="c")
        d = em_ranking.rank(design, np.zeros((64, 64)))["design"]
        self.assertEqual((d["net_type"], d["activity_scale"], d["activity_command"]), ("ground", 2.0, "c"))

    def test_words_swap_between_power_and_ground(self):
        power, ground = em_ranking._words(_result()), em_ranking._words(self._ground())
        self.assertEqual((power["current"], power["to"], power["pins"], power["flow"]),
                         ("supply current", "the supply", "power pins", "enters"))
        self.assertEqual((ground["current"], ground["to"], ground["pins"], ground["flow"]),
                         ("ground return current", "ground", "ground pins", "leaves"))


def _tied_result():
    def via(i, x, y, layer, j):
        return {"id": f"v{i}", "kind": "via", "layer": layer, "rank": i + 1, "x": x, "y": y, "j_ma_cm2": j, "current_a": 3.5e-4,
                "share": 0.1}

    r = _result()
    r["units"] = [
        via(0, 17.14, 11.2, "metal1-metal2", 2.4347), via(1, 17.14, 11.2, "metal2-metal3", 2.4347),
        via(2, 17.14, 11.2, "metal3-metal4", 2.4347), via(3, 17.14, 25.2, "metal1-metal2", 2.4265),
    ]
    r["classes"] = ["via"]
    r["scenarios"] = [{"dt_c": 5, "ea_ev": 0.7, "n": 1, "classes": {"via": {"changed": True}}}]
    return r


class TestTies(unittest.TestCase):
    def test_tied_stack_is_named_with_its_layer_pairs_and_the_margin(self):
        out = em_ranking.build_answers(_tied_result())
        text = next(s for s in out if s.startswith("The most stressed vias are"))
        self.assertIn("a stack of 3 vias", text)
        self.assertIn("(17.14, 11.20) um on metal1-metal2, metal2-metal3, metal3-metal4", text)
        self.assertIn("tied at 2.435 MA/cm²", text)
        self.assertIn("next distinct via, at (17.14, 25.20) um, is 0.3% lower in J", text)

    def test_margin_is_left_out_when_the_worst_unit_never_changes(self):
        r = _tied_result()
        r["scenarios"][0]["classes"]["via"]["changed"] = False
        text = " ".join(em_ranking.build_answers(r))
        self.assertIn("a stack of 3 vias", text)
        self.assertNotIn("next distinct", text)

    def test_single_worst_unit_has_no_tie_sentence(self):
        text = " ".join(em_ranking.build_answers(_result()))
        self.assertNotIn("tied at", text)
        self.assertNotIn("next distinct", text)


class TestSupplySentence(unittest.TestCase):
    def test_bump_larger_than_die_ties_the_top_layer_to_the_supply(self):
        text = em_ranking.supply_sentence(_result({"metal4": {"total": 11, "nonzero": 0}}, bump=BUMP))
        self.assertIn("bump larger than the die", text)
        self.assertIn("PDNSim tied every metal4 node to the supply", text)
        self.assertIn("not a real pad or bump layout", text)

    def test_bump_smaller_than_die(self):
        text = em_ranking.supply_sentence(_result(die=(0, 0, 400, 400), bump=BUMP))
        self.assertIn("smaller than the die", text)
        self.assertNotIn("tied to the supply", text)

    def test_bump_larger_than_die_names_the_top_layer_from_the_data(self):
        r = _result({"metal7": {"total": 11, "nonzero": 0}}, bump=BUMP)
        r["assumptions"]["top_layer"] = "metal7"
        text = em_ranking.supply_sentence(r)
        self.assertIn("PDNSim tied every metal7 node to the supply (consistent with a 70 um bump larger than the die)", text)
        self.assertIn("metal7 carries no current and current enters through the vias below it", text)

    def test_no_bump_and_a_pin_covering_the_top_layer_says_the_pin_is_the_supply(self):
        r = _result({"metal4": {"total": 11, "nonzero": 0}}, supply_pins=PIN_COVERING)
        text = em_ranking.supply_sentence(r)
        self.assertEqual(text, (
            "PDNSim used the design's own VDD pin as its supply. The pin has 8 shapes on metal4, which cover the metal4 straps, so "
            "every metal4 node is a supply point (this is the pin definition; the tool reports a bump pattern only when the design "
            "has no such pin). metal4 carries no current; current enters through the vias below it. This is PDNSim's supply model, "
            "not a real pad or bump layout."))
        self.assertEqual(text.count("not a real pad or bump layout"), 1)

    def test_pin_shapes_that_do_not_cover_the_top_layer_are_not_said_to_cover_it(self):
        pins = {"pins": [{"name": "VDD", "n_shapes": 8, "n_top_shapes": 8}], "n_top_wires": 11, "n_top_wires_overlapped": 3}
        text = em_ranking.supply_sentence(_result({"metal4": {"total": 11, "nonzero": 0}}, supply_pins=pins))
        self.assertIn("pin shapes on metal4 (8), and 3 of the 11 metal4 wire rectangles overlap one of them", text)
        self.assertIn("is not identified from the files", text)
        self.assertNotIn("cover", text)
        self.assertNotIn("used the design's own", text)

    def test_no_bump_and_no_pin_says_the_supply_points_are_not_identified(self):
        text = em_ranking.supply_sentence(_result({"metal4": {"total": 11, "nonzero": 0}}))
        self.assertIn("reported no bump pattern, and which nodes are its supply points is not identified from the files", text)
        self.assertIn("PDNSim ties metal4 to the supply. metal4 carries no current; current enters through the vias below it", text)
        self.assertNotIn("cover", text)
        self.assertNotIn("carries no current", em_ranking.supply_sentence(_result()))

    def test_a_pin_off_the_top_layer_is_said_to_have_no_shapes_there(self):
        pins = {"pins": [{"name": "VDD", "n_shapes": 4, "n_top_shapes": 0}], "n_top_wires": 11, "n_top_wires_overlapped": 0}
        text = em_ranking.supply_sentence(_result({"metal4": {"total": 11, "nonzero": 0}}, supply_pins=pins))
        self.assertIn("The design's own VDD pin has no shapes on metal4.", text)

    def test_bump_smaller_than_die_with_a_dead_top_layer_does_not_invent_sources(self):
        text = em_ranking.supply_sentence(_result({"metal4": {"total": 11, "nonzero": 0}}, die=(0, 0, 400, 400), bump=BUMP))
        self.assertIn("PDNSim assumed a bump pattern of 140 um pitch and 70 um size. metal4 carries no current.", text)
        self.assertNotIn("only near the bumps", text)

    def test_the_old_claim_that_pins_are_not_supply_points_is_never_generated(self):
        dead = {"metal4": {"total": 11, "nonzero": 0}}
        cases = [_result(), _result(dead), _result(dead, supply_pins=PIN_COVERING), _result(bump=BUMP), _result(dead, bump=BUMP),
                 _result(die=(0, 0, 400, 400), bump=BUMP), _result(dead, net="VSS", net_type="ground", supply_pins=PIN_COVERING)]
        for r in cases:
            for text in (em_ranking.supply_sentence(r), " ".join(em_ranking.build_answers(r)), em_ranking.supply_dependence_sentence(r)):
                self.assertNotIn("not supply points", text)
                self.assertNotIn("pins were used", text)
                self.assertNotIn("ideal supply points", text)
            self.assertIn("not a real pad or bump layout", em_ranking.supply_sentence(r))
            self.assertEqual(em_ranking.supply_sentence(r).count("not a real pad or bump layout"), 1)
        html = em_ranking.build_html(em_ranking.rank(synthetic_design(), np.zeros((64, 64))))
        self.assertNotIn("not supply points", html)

    def test_dependence_sentence_names_the_scenario_and_the_drop_and_keeps_no_one_off_figure(self):
        ir = {"worst_drop_v": 0.0112, "drop_pct": 1.02, "max_current_a": 1.9e-3}
        design = em_ranking.supply_dependence_sentence(_result(name="nangate45/ibex", ir_summary=ir))
        self.assertEqual(design, (
            "Which pieces rank worst can depend on where current enters the grid. This run uses the design's own supply; worst IR "
            "drop here 1.02% (from PDNSim's report). How far the top wires and vias move under other what-if layouts is shown by "
            "em_compare.py when such runs exist."))
        for supply in ("design", "nopin", "quad"):
            for name in ("nangate45/ibex", "nangate45/swerv"):
                text = em_ranking.supply_dependence_sentence(_result(name=name, supply=supply, ir_summary=ir))
                self.assertNotIn("18.9", text)
                self.assertNotIn("reviewer", text)
        self.assertIn("pin removed", em_ranking.supply_dependence_sentence(_result(supply="nopin", ir_summary=ir)))
        self.assertIn("quadrant", em_ranking.supply_dependence_sentence(_result(supply="quad", ir_summary=ir)))
        self.assertNotIn("worst IR drop", em_ranking.supply_dependence_sentence(_result()))

    def test_limits_list_carries_the_dependence_sentence(self):
        text = em_ranking.build_html(em_ranking.rank(synthetic_design(), np.zeros((64, 64))))
        self.assertIn("Which pieces rank worst can depend on where current enters the grid.", text)


SOURCES_240 = {"total": 240, "by_layer": {"metal7": 240}, "points_um": []}
QUAD_SOURCES = {"total": 2, "by_layer": {"metal4": 2}, "points_um": [["metal4", 17.14, 5.6], ["metal4", 17.14, 28.0]]}


class TestSupplyLayouts(unittest.TestCase):
    def _nopin(self, **kw):
        return _result({"metal7": {"total": 11, "nonzero": 11}}, name="nangate45/ibex", supply="nopin", pins_removed=1, **kw)

    def test_nopin_with_a_bump_line_says_what_was_removed_and_counts_the_points(self):
        sources = {"total": 18, "by_layer": {"metal7": 18}, "points_um": []}
        text = em_ranking.supply_sentence(self._nopin(bump=BUMP, sources=sources))
        self.assertEqual(text, (
            "What-if supply layout: the design's own VDD pin was removed for this run (1 removed), so PDNSim used its default bump "
            "pattern of 140 um pitch and 70 um size; 18 nodes on metal7 were supply points (counted from PDNSim's exported "
            "circuit). This is a what-if, not a real pad or bump layout; it says nothing about which layout is right."))

    def test_nopin_without_a_bump_line_says_so_and_cautions(self):
        text = em_ranking.supply_sentence(self._nopin())
        self.assertIn("removed for this run (1 removed), but PDNSim printed no bump pattern", text)
        self.assertIn("Treat this run with caution.", text)
        self.assertNotIn("used its default bump pattern", text)

    def test_quad_never_uses_the_pin_text_even_when_the_geometry_still_holds_the_pin(self):
        r = _result({"metal4": {"total": 11, "nonzero": 0}}, supply="quad", pins_removed=1, sources=QUAD_SOURCES, supply_pins=PIN_COVERING)
        text = em_ranking.supply_sentence(r)
        self.assertEqual(text, (
            "What-if, deliberately pad-limited: 2 supply points at (17.14, 5.60); (17.14, 28.00) um on metal4, nearest the quadrant "
            "centres. The design's own VDD pin was removed (1 removed) and PDNSim was given these points instead. This is a "
            "what-if, not a real pad or bump layout; it says nothing about which layout is right."))
        self.assertNotIn("used the design's own", text)

    def test_quad_on_a_design_without_the_pin_says_so_instead_of_claiming_a_removal(self):
        r = _result({"metal4": {"total": 11, "nonzero": 0}}, supply="quad", pins_removed=0, sources=QUAD_SOURCES)
        text = em_ranking.supply_sentence(r)
        self.assertIn("The design has no VDD pin, so none was removed, and PDNSim was given these points instead.", text)
        self.assertNotIn("was removed (0 removed)", text)

    def test_dependence_sentence_says_leaves_for_the_ground_net(self):
        ground = em_ranking.supply_dependence_sentence(_result(net="VSS", net_type="ground"))
        self.assertIn("can depend on where current leaves the grid.", ground)
        self.assertNotIn("enters", ground)
        self.assertIn("where current enters the grid.", em_ranking.supply_dependence_sentence(_result()))

    def test_quad_without_an_exported_circuit_names_the_requested_points(self):
        r = _result(supply="quad", pins_removed=0, vsrc_points=[[1.0, 2.0]])
        self.assertIn("1 supply points at (1.00, 2.00) um, nearest", em_ranking.supply_sentence(r))

    def test_every_what_if_sentence_says_what_if_and_none_claims_more(self):
        cases = [self._nopin(bump=BUMP), self._nopin(), _result(supply="quad", sources=QUAD_SOURCES, pins_removed=1)]
        for r in cases:
            for text in (em_ranking.supply_sentence(r), em_ranking.supply_dependence_sentence(r)):
                for word in ("realistic", "lifetime", "signoff"):
                    self.assertNotIn(word, text)
            self.assertIn("what-if", em_ranking.supply_sentence(r))
            self.assertEqual(em_ranking.supply_sentence(r).count("not a real pad or bump layout"), 1)
        self.assertNotIn("what-if", em_ranking.supply_sentence(_result()))

    def test_design_run_adds_the_source_count_only_when_the_circuit_was_exported(self):
        plain = em_ranking.supply_sentence(_result({"metal4": {"total": 11, "nonzero": 0}}))
        counted = em_ranking.supply_sentence(_result({"metal4": {"total": 11, "nonzero": 0}}, sources=SOURCES_240))
        self.assertNotIn("supply points (counted", plain)
        self.assertIn("240 nodes on metal7 were supply points (counted from PDNSim's exported circuit). This is PDNSim's supply model", counted)

    def test_reviewer_notes_are_not_given_to_a_pin_removed_ibex_run(self):
        reviewed = _result(name="nangate45/ibex")
        self.assertNotIn("not checked for", em_ranking.pin_link_caveat(reviewed))
        self.assertNotIn("not checked for", em_ranking.balance_note(reviewed))
        for supply in ("nopin", "quad"):
            r = _result(name="nangate45/ibex", supply=supply)
            self.assertIn(f"not checked for nangate45/ibex VDD with the {supply} what-if supply", em_ranking.pin_link_caveat(r))
            self.assertIn("gcd and ibex only, at default activity with the design's own supply.", em_ranking.balance_note(r))

    def test_old_ranking_without_supply_counts_as_the_design_supply(self):
        r = _result()
        del r["design"]["supply"]
        self.assertEqual(em_ranking.supply_sentence(r), em_ranking.supply_sentence(_result()))

    def test_rank_copies_supply_fields_sources_and_ir_summary(self):
        design = synthetic_design()
        design.update({"sources": SOURCES_240, "ir_summary": {"worst_drop_v": 0.1, "drop_pct": 2.0, "max_current_a": 1e-3}})
        design["meta"] = dict(design["meta"], supply="nopin", pins_removed=1, vsrc_points_um=None)
        out = em_ranking.rank(design, np.zeros((64, 64)))
        self.assertEqual((out["design"]["supply"], out["design"]["pins_removed"]), ("nopin", 1))
        self.assertEqual(out["assumptions"]["sources"]["total"], 240)
        self.assertEqual(out["assumptions"]["ir_summary"]["drop_pct"], 2.0)
        self.assertIn("What-if supply layout", " ".join(out["answers"]))
        json.dumps(out["design"], allow_nan=False)


PIN_COVERING = {"pins": [{"name": "VDD", "n_shapes": 8, "n_top_shapes": 8}], "n_top_wires": 8, "n_top_wires_overlapped": 8}


class TestSupplyPins(unittest.TestCase):
    TOP = [["metal7", 0, 0, 100, 10], ["metal7", 0, 20, 100, 30], ["metal6", 0, 0, 5, 100]]

    def _geo(self, shapes):
        geo = geometry(self.TOP)
        geo["pins"] = [{"name": "VDD", "shapes": shapes}]
        return geo

    def test_shapes_that_sit_on_the_straps_cover_every_top_wire(self):
        out = em_ranking.supply_pins(self._geo([["metal7", 0, 0, 100, 10], ["metal7", 0, 20, 100, 30]]), "metal7")
        self.assertEqual(out, {"pins": [{"name": "VDD", "n_shapes": 2, "n_top_shapes": 2}], "n_top_wires": 2, "n_top_wires_overlapped": 2})

    def test_a_shape_on_another_layer_or_off_the_straps_overlaps_nothing(self):
        out = em_ranking.supply_pins(self._geo([["metal6", 0, 0, 100, 10], ["metal7", 0, 40, 100, 50], ["metal7", 100, 0, 110, 10]]), "metal7")
        self.assertEqual((out["n_top_wires"], out["n_top_wires_overlapped"]), (2, 0))
        self.assertEqual(out["pins"][0]["n_top_shapes"], 2)

    def test_a_net_without_pins_gives_an_empty_list(self):
        geo = geometry(self.TOP)
        self.assertEqual(em_ranking.supply_pins(geo, "metal7")["pins"], [])

    def test_rank_puts_the_pin_summary_into_the_assumptions_and_the_ranking_file_content(self):
        design = synthetic_design()
        design["geometry"]["pins"] = [{"name": "VDD", "shapes": [["metal1", 0, 4.9, 10, 5.1]]}]
        a = em_ranking.rank(design, np.zeros((64, 64)))["assumptions"]
        self.assertEqual(a["supply_pins"]["pins"], [{"name": "VDD", "n_shapes": 1, "n_top_shapes": 1}])
        self.assertEqual((a["supply_pins"]["n_top_wires"], a["supply_pins"]["n_top_wires_overlapped"]), (3, 1))
        json.dumps(a, allow_nan=False)


class TestResolutionSentence(unittest.TestCase):
    def test_upsampled_only_when_grid_is_smaller_than_the_pattern(self):
        small = em_ranking.resolution_sentence(_result())
        self.assertIn("8x8 grid, upsampled to 64x64", small)
        self.assertIn("4.6 um", small)
        r = _result(die=(0, 0, 400, 400))
        r["assumptions"]["hotspot_grid"] = 64
        self.assertNotIn("upsampled", em_ranking.resolution_sentence(r))


class TestChecks(unittest.TestCase):
    def test_a1b_always_prints_the_ratio_and_fails_above_one(self):
        ok = {c["id"]: c for c in em_ranking.build_checks(_result(pin_a=8.2e-6))}
        self.assertTrue(ok["A1b"]["passed"])
        self.assertIn("82.0%", ok["A1b"]["detail"])
        bad = {c["id"]: c for c in em_ranking.build_checks(_result(pin_a=2e-5))}
        self.assertFalse(bad["A1b"]["passed"])
        self.assertIn("200.0%", bad["A1b"]["detail"])

    def test_a1d_states_the_dropped_pre_registered_check(self):
        c = {c["id"]: c for c in em_ranking.build_checks(_result())}["A1d"]
        self.assertIsNone(c["passed"])
        self.assertIn("not met by this definition (98.0%)", c["detail"])
        self.assertIn("pin links are about 2% of rows", c["detail"])

    def test_a1b_says_it_covers_em_rpt_rows_only(self):
        c = {c["id"]: c for c in em_ranking.build_checks(_result())}["A1b"]["detail"]
        self.assertIn("computed over em.rpt rows only", c)
        self.assertIn("grid-to-cell-pin links are not in em.rpt", c)
        self.assertIn("111% on gcd, 99.9% on ibex", c)
        self.assertIn("is not ranked", c)

    def test_a5_is_an_information_item_without_a_verdict(self):
        c = {c["id"]: c for c in em_ranking.build_checks(_result())}["A5"]
        self.assertEqual(c["status"], "info")
        self.assertIsNone(c["passed"])
        self.assertIn("current balance cannot be checked from em.rpt alone", c["detail"])
        self.assertIn("write_pg_spice", c["detail"])
        self.assertIn("the tool itself repeats only the comparison of via currents, in check A2", c["detail"])
        self.assertNotIn("does not repeat it", c["detail"])
        for word in ("inconsistent", "FAIL", "failed", "not confirmed"):
            self.assertNotIn(word, c["title"] + c["detail"])
        self.assertEqual(em_ranking._status(c), "info")

    def test_a2_names_the_power_file_and_its_digits(self):
        c = {c["id"]: c for c in em_ranking.build_checks(_result())}["A2"]["detail"]
        self.assertIn("A2 uses the total power from power_report.txt (9 digits after the decimal point).", c)
        r = _result()
        r["design"]["power_source"] = {"file": "ir_report.txt", "digits": 2}
        c = {c["id"]: c for c in em_ranking.build_checks(r)}["A2"]["detail"]
        self.assertIn("A2 uses the total power from ir_report.txt (2 digits after the decimal point).", c)

    def test_a2_says_what_it_does_not_show(self):
        r = _result()
        c = {c["id"]: c for c in em_ranking.build_checks(r)}["A2"]
        self.assertIn("does not check the supply model, pin links or wires", c["detail"])


class TestA2Guards(unittest.TestCase):
    def _checks(self, **kw):
        r = _result(**kw)
        r["checks"] = em_ranking.build_checks(r)
        return r, {c["id"]: c for c in r["checks"]}

    def _not_computed(self, **kw):
        r, checks = self._checks(**kw)
        a2 = checks["A2"]
        self.assertEqual((a2["passed"], em_ranking._status(a2)), (None, "not computed"))
        self.assertNotIn("pairs", a2)
        self.assertNotIn("excess", checks["A2u"]["detail"])
        self.assertIn("was not computed: " + a2["detail"], " ".join(em_ranking.build_answers(r)))
        self.assertNotIn("A2 reports", checks["A5"]["detail"])
        return a2["detail"]

    def test_a_solve_whose_loads_do_not_match_the_run_is_not_judged(self):
        self.assertEqual(self._not_computed(solve=_solve(load_sum_a=2e-3)), (
            "the circuit solve does not belong to this run (its loads add to 0.002 A, this run's supply current is 0.001 A); "
            "re-extract."))
        self._not_computed(solve=_solve(load_sum_a=0.98e-3))
        for load in (1.009e-3, 0.991e-3):
            self.assertTrue(self._checks(solve=_solve(load_sum_a=load))[1]["A2"]["passed"])

    def test_via_disagreement_over_the_limit_fails_and_says_both_numbers(self):
        self.assertEqual(em_ranking.VIA_AGREEMENT_LIMIT, 0.05)
        a2 = self._checks(worst=0.5389)[1]["A2"]
        self.assertIs(a2["passed"], False)
        self.assertIn("1e-07 A: 53.89% (limit 5%), above the limit, so this check fails;", a2["detail"])
        self.assertIs(self._checks(worst=0.0501)[1]["A2"]["passed"], False)
        ok = self._checks(worst=0.05)[1]["A2"]
        self.assertTrue(ok["passed"])
        self.assertIn("1e-07 A: 5.00% (limit 5%);", ok["detail"])
        self.assertNotIn("above the limit", ok["detail"])

    def test_no_via_above_the_floor_does_not_pass(self):
        a2 = self._checks(worst=None)[1]["A2"]
        self.assertIs(a2["passed"], False)
        self.assertIn("No via above 1e-07 A could be compared with the solve, so the agreement could not be judged and this check "
                      "does not pass;", a2["detail"])

    def test_an_unknown_load_polarity_is_not_judged(self):
        self.assertIsNone(em_core.signed_conservation([], {}, 1.0, 0.0, "power", "sink", ["metal3"], ["metal1"]))
        detail = self._not_computed(signed=None, solve=_solve(polarity="sink"))
        self.assertIn("load polarity as 'sink', which is neither 'draw' nor 'inject'", detail)

    def test_empty_layer_lists_judge_no_pair(self):
        for sources, loads in (((), ("metal1",)), (("metal3",), ()), ((), ())):
            (p,) = em_core.signed_conservation([_via_row(1, 1e-3)], {_key(1): 1e-3}, 1e-3, 1e-12, "power", "draw", list(sources),
                                               list(loads))
            self.assertFalse(p["applicable"], (sources, loads))
            a2 = self._checks(signed=[p], solve=_solve(sources=sources, loads=loads))[1]["A2"]
            self.assertIs(a2["passed"], False)
            self.assertIn("not judged, because the solve names no source layer or no load layer", a2["detail"])

    def test_the_html_statistics_line_says_the_sum_is_unsigned(self):
        text = em_ranking.build_html(em_ranking.rank(synthetic_design(), np.zeros((64, 64))))
        self.assertIn("<li>Via current added without sign (A2u, information only), per adjacent layer pair, over supply current: ", text)

    def test_a5_claims_the_tool_comparison_only_when_a2_was_computed(self):
        claim = "; for this run, A2 reports the tool's own via comparison."
        head = "The reviewer's one-off check covered VDD of nangate45 gcd and ibex only"
        for kw in (dict(name="nangate45/swerv"), dict(net="VSS", net_type="ground")):
            self.assertIn(head + claim, self._checks(**kw)[1]["A5"]["detail"])
            self.assertIn(head + claim, self._checks(worst=0.5, **kw)[1]["A5"]["detail"])
            self.assertTrue(self._checks(signed=None, **kw)[1]["A5"]["detail"].endswith(head + "."))
        for kw in (dict(scale=0.5), dict(supply="quad"), dict(name="nangate45/ibex", supply="nopin")):
            self.assertIn(head + ", at default activity with the design's own supply" + claim, self._checks(**kw)[1]["A5"]["detail"])
        self.assertNotIn(head, self._checks()[1]["A5"]["detail"])


class TestA2Text(unittest.TestCase):
    def _run(self, signed, unsigned=1.0, **kw):
        r = _result(signed=signed, **kw)
        r["conservation"] = [{"pair": "a-b", "ratio": unsigned}]
        r["checks"] = em_ranking.build_checks(r)
        return r

    def _checks(self, r):
        return {c["id"]: c for c in r["checks"]}

    def _cautions(self, r):
        return [s for s in em_ranking.build_answers(r) if "A2" in s and not s.startswith("2 short links")]

    def test_a_pass_gives_no_caution(self):
        r = self._run([_pair(n_reverse=3, reverse_share=0.031)], 1.062, supply="nopin", pins_removed=1)
        self.assertTrue(self._checks(r)["A2"]["passed"])
        self.assertEqual(self._cautions(r), [])
        self.assertIn("3 vias carry current against the downward direction, 3.10% of the supply current", self._checks(r)["A2"]["detail"])
        self.assertIn("Over all layer pairs, 3 vias carry current against the downward direction.", self._checks(r)["A2"]["detail"])

    def test_a_fail_is_cautioned_the_same_way_for_every_supply(self):
        for supply in ("design", "nopin", "quad"):
            r = self._run([_pair(ratio=0.9)], supply=supply, pins_removed=1)
            self.assertIs(self._checks(r)["A2"]["passed"], False)
            (text,) = self._cautions(r)
            self.assertTrue(text.startswith("Caution: check A2 (signed via current through each layer pair equals the supply current) "
                                            "failed, so the currents here should not be trusted. a-b: signed sum 0.9000"))
            self.assertNotIn("reviewer", text)

    def test_the_whole_interval_must_lie_inside_the_tolerance(self):
        for pair, want in ((_pair(ratio=1.0, unknown=0.005), True), (_pair(ratio=0.995, unknown=0.008), False),
                           (_pair(ratio=1.005, unknown=0.008), False), (_pair(ratio=1.02), False)):
            self.assertIs(self._checks(self._run([pair]))["A2"]["passed"], want, pair)
        detail = self._checks(self._run([_pair(unknown=0.005)]))["A2"]["detail"]
        self.assertIn("No via whose direction is known carries current against the downward direction.", detail)

    def test_pairs_that_are_not_applicable_are_not_judged_and_none_applicable_fails(self):
        ok = self._checks(self._run([_pair(), _pair("c-d", ratio=0.5, applicable=False)]))["A2"]
        self.assertTrue(ok["passed"])
        self.assertIn("c-d: signed sum 0.5000", ok["detail"])
        self.assertIn("not judged, because this pair need not carry the whole current", ok["detail"])
        for signed in ([_pair(applicable=False)], []):
            none = self._checks(self._run(signed))["A2"]
            self.assertIs(none["passed"], False)
            self.assertIn("No layer pair could be judged, which counts as a failure.", none["detail"])

    def test_not_computed_is_never_a_pass_or_a_failure(self):
        r = self._run(None, 1.0)
        a2 = self._checks(r)["A2"]
        self.assertIsNone(a2["passed"])
        self.assertEqual((a2["status"], em_ranking._status(a2)), ("not computed", "not computed"))
        self.assertEqual(a2["detail"], "this folder was extracted before the circuit solve was added; re-run extract_em_segments.py "
                                       "with the same options.")
        (text,) = self._cautions(r)
        self.assertEqual(text, "Check A2 (signed via current through each layer pair equals the supply current) was not computed: "
                               + a2["detail"])
        self.assertNotIn("Caution", text)

    def test_a_folder_without_via_flow_is_ranked_as_not_computed(self):
        self.assertIsNone(em_core.load_via_flow(os.path.join(_HERE, "no_such_folder", "via_flow.csv")))
        r = em_ranking.rank(synthetic_design(), np.zeros((64, 64)))
        self.assertEqual(em_ranking._status(self._checks(r)["A2"]), "not computed")
        self.assertIn("<td>not computed</td>", em_ranking.build_html(r))

    def test_the_excess_is_explained_only_for_a_passing_run_whose_numbers_agree(self):
        why = "(the excess is current flowing against the main direction)"
        good = _pair(n_reverse=2, reverse_share=0.03)
        text = self._checks(self._run([good], 1.06))["A2u"]
        self.assertEqual(text["detail"], f"a-b: 1.0600 {why} (sum of via current without sign / supply current).")
        self.assertEqual((text["passed"], text["status"]), (None, "info"))
        cases = ([_pair(ratio=0.9, n_reverse=2, reverse_share=0.03)], [good, _pair("c-d", ratio=0.5)],
                 [_pair(n_reverse=2, reverse_share=0.03, abs_ratio=1.1)], [_pair()],
                 [_pair(), _pair("c-d", n_reverse=2, reverse_share=0.03, applicable=False)], None)
        for signed in cases:
            self.assertNotIn(why, self._checks(self._run(signed, 1.06))["A2u"]["detail"], signed)

    def test_a_failed_a1a_keeps_its_caution(self):
        r = self._run([_pair()])
        r["via_match"] = {"matched_current_share": 0.5, "duplicate_rows": 0}
        r["checks"] = em_ranking.build_checks(r)
        self.assertTrue(any("Caution: check A1a failed, so the currents here should not be trusted." in s for s in em_ranking.build_answers(r)))


def _via_row(x, current, layer0="metal1", layer1="metal2"):
    return row(layer0, x, 0.0, layer1, x, 0.0, current)


def _key(x, layer0="metal1", layer1="metal2"):
    return (layer0, "%.4f" % x, "0.0000", layer1, "%.4f" % x, "0.0000")


class TestSignedConservation(unittest.TestCase):
    ROWS = [_via_row(1, 1e-3), _via_row(2, 1e-3), _via_row(3, 1e-3), _via_row(4, 1e-3)]
    FLOW = {_key(1): 1e-3, _key(2): -1e-3, _key(3): 1e-3, _key(4): 1e-3}

    def _signed(self, rows=None, flow=None, total=2e-3, net_type="power", polarity="draw", sources=("metal3",), loads=("metal1",)):
        return em_core.signed_conservation(rows or self.ROWS, self.FLOW if flow is None else flow, total, 1e-12, net_type, polarity,
                                           list(sources), list(loads))

    def test_a_reverse_via_is_subtracted_and_counted(self):
        (p,) = self._signed()
        self.assertEqual((p["pair"], p["n_reverse"], p["n_undetermined"], p["applicable"]), ("metal1-metal2", 1, 0, True))
        for key, want in (("ratio", 1.0), ("lo", 1.0), ("hi", 1.0), ("abs_ratio", 2.0), ("reverse_share", 0.5), ("reverse_a", 1e-3),
                          ("net_a", 2e-3)):
            self.assertAlmostEqual(p[key], want, msg=key)

    def test_a_wrong_total_shows_as_a_ratio_away_from_one(self):
        self.assertAlmostEqual(self._signed(total=4e-3)[0]["ratio"], 0.5)

    def test_unknown_directions_widen_the_interval(self):
        flow = dict(self.FLOW)
        del flow[_key(4)]
        flow[_key(3)] = 1e-13
        (p,) = self._signed(flow=flow)
        self.assertEqual(p["n_undetermined"], 2)
        self.assertAlmostEqual(p["undetermined_a"], 2e-3)
        self.assertAlmostEqual(p["ratio"], 0.0)
        self.assertAlmostEqual(p["lo"], -1.0)
        self.assertAlmostEqual(p["hi"], 1.0)

    def test_em_rpt_rows_listed_upper_layer_first_use_the_same_key(self):
        rows = [row("metal2", r["x0"], 0.0, "metal1", r["x1"], 0.0, r["current_a"]) for r in self.ROWS]
        self.assertAlmostEqual(self._signed(rows=rows)[0]["ratio"], 1.0)

    def test_applicability_follows_the_source_and_load_layers(self):
        self.assertTrue(self._signed(sources=("metal2",))[0]["applicable"])
        self.assertFalse(self._signed(sources=("metal1",))[0]["applicable"])
        self.assertFalse(self._signed(sources=("metal3", "metal1"))[0]["applicable"])
        self.assertFalse(self._signed(loads=("metal2",))[0]["applicable"])

    def test_ground_with_loads_written_as_draws_is_a_mirror_image(self):
        (p,) = self._signed(net_type="ground")
        self.assertAlmostEqual(p["ratio"], 1.0)
        self.assertEqual(p["n_reverse"], 1)

    def test_the_direction_follows_the_recorded_polarity(self):
        negated = {k: -v for k, v in self.FLOW.items()}
        for net_type in ("power", "ground"):
            self.assertAlmostEqual(self._signed(flow=negated, net_type=net_type, polarity="inject")[0]["ratio"], 1.0)
            self.assertAlmostEqual(self._signed(net_type=net_type, polarity="inject")[0]["ratio"], -1.0)

    def test_shared_keys_are_summed_and_counted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "via_flow.csv")
            with open(path, "w") as f:
                f.write("layer0,x0,y0,layer1,x1,y1,down_a,r_ohm\n" + "metal1,1.0000,0.0000,metal2,1.0000,0.0000,2.0e-03,1.0\n" * 2
                        + "metal1,2.0000,0.0000,metal2,2.0000,0.0000,-1.0e-03,1.0\n")
            flow, n_multi = em_core.load_via_flow(path)
        self.assertEqual((flow, n_multi), ({_key(1): 4e-3, _key(2): -1e-3}, 1))

    def test_agreement_uses_rows_above_the_floor_and_counts_unmatched_rows(self):
        rows = [_via_row(1, 1.01e-3), _via_row(2, 1e-3), _via_row(3, 5e-8), _via_row(9, 1e-3)]
        out = em_core.solve_agreement(rows, {_key(1): 1e-3, _key(2): -1e-3, _key(3): 1e-3})
        self.assertAlmostEqual(out["worst_rel"], 0.01 / 1.01)
        self.assertEqual((out["n_compared"], out["n_unmatched"]), (2, 1))
        self.assertIsNone(em_core.solve_agreement([_via_row(3, 5e-8)], {})["worst_rel"])


# stacks A and D are fed from metal3; A also feeds the load at E through metal1, up via C to metal2, and down again
NETLIST = """* Netlist for VDD on default
R0 Node_metal3_2000_0 Node_metal2_2000_0 R=1.0
R1 Node_metal2_2000_0 Node_metal1_2000_0 R=1.0
R2 Node_metal1_2000_0 Node_metal1_4000_0 R=0.1
R3 Node_metal2_4000_0 Node_metal1_4000_0 R=1.0
R4 Node_metal2_4000_0 Node_metal2_6000_0 R=0.1
R5 Node_metal2_6000_0 ITermNode_metal1_6000_0 R=1.0
R6 Node_metal3_8000_0 Node_metal2_8000_0 R=1.0
R7 Node_metal2_8000_0 ITermNode_metal1_8000_0 R=1.0
I0 ITermNode_metal1_6000_0 0 DC 1.0e-03
I1 ITermNode_metal1_8000_0 0 DC 1.0e-03
V0 Node_metal3_2000_0 0 DC 1.100000
V1 Node_metal3_8000_0 0 DC 1.100000
.OP
.END
"""


def _netlist(text):
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "pg.sp")
        with open(path, "w") as f:
            f.write(text)
        return em_solve.parse_pg_spice(path)


class TestNetlist(unittest.TestCase):
    def test_resistors_loads_and_sources_are_read(self):
        net = _netlist(NETLIST)
        self.assertEqual(len(net["R"]), 8)
        self.assertEqual(net["R"][5], ("Node_metal2_6000_0", "ITermNode_metal1_6000_0", 1.0))
        self.assertEqual(net["I"], {"ITermNode_metal1_6000_0": 1e-3, "ITermNode_metal1_8000_0": 1e-3})
        self.assertEqual(net["V"], {"Node_metal3_2000_0": 1.1, "Node_metal3_8000_0": 1.1})

    def test_an_unknown_line_fails_loudly(self):
        with self.assertRaises(ValueError):
            _netlist("C0 a b 1.0\n")

    def test_load_polarity(self):
        self.assertEqual(em_solve.load_polarity({"I": {"a": 1.0, "b": 0.0}}), "draw")
        self.assertEqual(em_solve.load_polarity({"I": {"a": -1.0}}), "inject")
        for loads in ({}, {"a": 0.0}, {"a": 1.0, "b": -1.0}):
            with self.assertRaises(ValueError):
                em_solve.load_polarity({"I": loads})

    def test_via_flows_put_the_lower_layer_first_and_point_downward(self):
        net = {"R": [("Node_metal2_61010_274400", "Node_metal1_62280_274400", 2.0),
                     ("Node_metal1_0_0", "Node_metal1_10_0", 1.0)]}
        v = {"Node_metal2_61010_274400": 1.0, "Node_metal1_62280_274400": 0.5, "Node_metal1_0_0": 1.0, "Node_metal1_10_0": 0.0}
        self.assertEqual(em_solve.via_flows(net, v, 2000), [{
            "layer0": "metal1", "x0": "31.1400", "y0": "137.2000", "layer1": "metal2", "x1": "30.5050", "y1": "137.2000",
            "down_a": 0.25, "r_ohm": 2.0}])


STUB = "R8 Node_metal3_2000_0 BPinNode_metal3_2600_0 R=1.000000e-03\n"


class TestBlockPinNode(unittest.TestCase):
    def _net(self):
        return _netlist(NETLIST.replace("I0 ", STUB + "I0 "))

    def test_a_stub_is_read_and_makes_no_via_even_across_layers(self):
        net = self._net()
        self.assertEqual(net["R"][-1], ("Node_metal3_2000_0", "BPinNode_metal3_2600_0", 1e-3))
        net["R"].append(("Node_metal1_2000_0", "BPinNode_metal3_2600_0", 1e-3))
        flows = em_solve.via_flows(net, {n: 0.0 for r in net["R"] for n in r[:2]}, 2000)
        self.assertEqual(len(flows), 6)

    def test_a_block_pin_node_is_not_a_load_or_source_layer(self):
        self.assertEqual(em_solve._layers(["Node_metal3_0_0", "BPinNode_metal7_0_0", "ITermNode_metal1_0_0"]), ["metal1", "metal3"])

    def test_an_unknown_node_name_stops_with_an_error(self):
        with self.assertRaises(ValueError):
            em_solve.via_flows({"R": [("Node_metal1_0_0", "FooNode_metal2_0_0", 1.0)]}, {}, 2000)
        with self.assertRaises(ValueError):
            em_solve._layers(["FooNode_metal2_0_0"])


@unittest.skipUnless(scipy, "scipy not installed")
class TestSolver(unittest.TestCase):
    def test_only_the_via_that_feeds_back_up_has_a_negative_downward_current(self):
        net = _netlist(NETLIST)
        v, residual = em_solve.solve(net)
        self.assertLess(residual, 1e-12)
        flows = em_solve.via_flows(net, v, 2000)
        self.assertEqual(len(flows), 6)
        self.assertEqual([(f["layer0"], f["x0"], f["layer1"]) for f in flows if f["down_a"] < 0], [("metal1", "2.0000", "metal2")])
        for f in flows:
            self.assertAlmostEqual(abs(f["down_a"]), 1e-3)

    def test_a_block_pin_stub_changes_no_via_current_or_layer(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "pg.sp")
            with open(path, "w") as f:
                f.write(NETLIST.replace("I0 ", STUB + "I0 "))
            em_solve.main(["--netlist", path, "--dbu", "2000", "--out-dir", tmp])
            flow, _ = em_core.load_via_flow(os.path.join(tmp, "via_flow.csv"))
            meta = em_core.read_json(os.path.join(tmp, "solve.json"))
        self.assertEqual((meta["n_nodes"], meta["n_resistors"]), (11, 9))
        self.assertEqual((meta["source_layers"], meta["load_layers"]), (["metal3"], ["metal1"]))
        self.assertEqual(len(flow), 6)
        for current in flow.values():
            self.assertAlmostEqual(abs(current), 1e-3)

    def test_the_written_files_give_a_signed_sum_of_one_on_power_and_on_the_ground_mirror_image(self):
        for net_type, volts in (("power", "1.100000"), ("ground", "0.000000")):
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "pg.sp")
                with open(path, "w") as f:
                    f.write(NETLIST.replace("1.100000", volts))
                em_solve.main(["--netlist", path, "--dbu", "2000", "--out-dir", tmp])
                flow, n_multi = em_core.load_via_flow(os.path.join(tmp, "via_flow.csv"))
                meta = em_core.read_json(os.path.join(tmp, "solve.json"))
            self.assertEqual((meta["n_nodes"], meta["n_resistors"], meta["n_sources"], n_multi), (10, 8, 2, 0))
            self.assertEqual((meta["source_layers"], meta["load_layers"], meta["load_polarity"]), (["metal3"], ["metal1"], "draw"))
            self.assertAlmostEqual(meta["load_sum_a"], 2e-3)
            rows = [row(k[0], float(k[1]), float(k[2]), k[3], float(k[4]), float(k[5]), abs(a)) for k, a in flow.items()]
            pairs = em_core.signed_conservation(rows, flow, 2e-3, 1e-12, net_type, meta["load_polarity"], meta["source_layers"],
                                                meta["load_layers"])
            self.assertEqual([(p["pair"], p["n_reverse"], p["applicable"]) for p in pairs],
                             [("metal1-metal2", 1, True), ("metal2-metal3", 0, True)])
            for p in pairs:
                self.assertAlmostEqual(p["ratio"], 1.0)


class TestPinShare(unittest.TestCase):
    def test_pin_statistics_and_check(self):
        rows = [
            row("metal1", 1.0, 5.0, "metal1", 2.0, 5.0, 3e-6),
            row("metal1", 4.0, 4.0, "metal1", 4.01, 4.05, 1e-6),
            row("metal1", 6.0, 4.0, "metal1", 6.01, 4.05, 2e-6),
        ]
        out = em_core.build_segments(rows, geometry([RAIL]), THICKNESS)
        pins = out["pin_connections"]
        self.assertEqual(len(pins), 2)
        self.assertAlmostEqual(sum(r["current_a"] for r in pins), 3e-6)
        self.assertAlmostEqual(max(r["current_a"] for r in pins), 2e-6)


class _Named:
    def __init__(self, name):
        self._name = name

    def getName(self):
        return self._name


class _FakeBox:
    def __init__(self, layer, x0, y0, x1, y1):
        self._layer, self._c = layer, (x0, y0, x1, y1)

    def getTechLayer(self):
        return _Named(self._layer)

    def xMin(self):
        return self._c[0]

    def yMin(self):
        return self._c[1]

    def xMax(self):
        return self._c[2]

    def yMax(self):
        return self._c[3]


class _FakeBPin:
    def __init__(self, boxes):
        self._boxes = boxes

    def getBoxes(self):
        return self._boxes


class _FakeBTerm(_Named):
    def __init__(self, name, net, pins):
        super().__init__(name)
        self._net, self._pins = net, pins

    def getNet(self):
        return self._net

    def getBPins(self):
        return self._pins


class _FakeNet(_Named):
    def getSWires(self):
        return []

    def getSigType(self):
        return "POWER"


class _FakeBlock:
    def __init__(self, nets, bterms):
        self._nets, self._bterms = nets, bterms

    def getDbUnitsPerMicron(self):
        return 1000

    def getDieArea(self):
        return _FakeBox("", 0, 0, 200000, 100000)

    def findNet(self, name):
        return self._nets[name]

    def getBTerms(self):
        return self._bterms


class TestGeometryPins(unittest.TestCase):
    def _run(self, net_name):
        vdd, vss = _FakeNet("VDD"), _FakeNet("VSS")
        shapes = [_FakeBox("metal7", 1000, 2000, 51000, 4000), _FakeBox("metal7", 1000, 12000, 51000, 14000)]
        bterms = [
            _FakeBTerm("VDD", vdd, [_FakeBPin(shapes[:1]), _FakeBPin(shapes[1:])]),
            _FakeBTerm("VSS", vss, [_FakeBPin([_FakeBox("metal7", 0, 0, 1000, 1000)])]),
            _FakeBTerm("clk", None, [_FakeBPin([_FakeBox("metal2", 0, 0, 1, 1)])]),
        ]
        block = _FakeBlock({"VDD": vdd, "VSS": vss}, bterms)
        chip = mock.Mock(getBlock=mock.Mock(return_value=block))
        db = mock.Mock(getChip=mock.Mock(return_value=chip))
        fake_odb = mock.Mock(dbDatabase=mock.Mock(create=mock.Mock(return_value=db)))
        out = os.path.join(tempfile.mkdtemp(), "geometry.json")
        self.addCleanup(lambda: os.path.exists(out) and os.remove(out))
        with mock.patch.dict(sys.modules, {"odb": fake_odb}):
            extract_em_segments.extract_geometry("x.odb", net_name, out)
        with open(out) as f:
            return json.load(f)

    def test_the_net_s_own_pins_are_recorded_with_their_shapes_in_um(self):
        geo = self._run("VDD")
        self.assertEqual(geo["pins"], [{"name": "VDD", "shapes": [["metal7", 1.0, 2.0, 51.0, 4.0], ["metal7", 1.0, 12.0, 51.0, 14.0]]}])
        self.assertEqual((geo["sig_type"], geo["net"], geo["wires"], geo["vias"]), ("POWER", "VDD", [], []))
        self.assertEqual(geo["die"], [0.0, 0.0, 200.0, 100.0])

    def test_pins_of_other_nets_and_unconnected_pins_are_left_out(self):
        self.assertEqual([p["name"] for p in self._run("VSS")["pins"]], ["VSS"])


class TestExtractErrors(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        cwd = os.getcwd()
        os.chdir(self.tmp.name)
        self.addCleanup(os.chdir, cwd)
        self.out = os.path.join(self.tmp.name, "out")

    def _results(self, sdc):
        d = os.path.join(self.tmp.name, "results", "nangate45", "gcd", "base")
        os.makedirs(d)
        open(os.path.join(d, "6_final.odb"), "w").close()
        if sdc:
            open(os.path.join(d, "6_final.sdc"), "w").close()

    def test_design_without_platform_is_a_clear_message(self):
        with self.assertRaises(SystemExit) as cm:
            extract_em_segments.run_design("gcd", "base", "VDD", self.out)
        self.assertIn("platform/design", str(cm.exception))

    def test_unknown_platform(self):
        with self.assertRaises(SystemExit) as cm:
            extract_em_segments.run_design("nope/gcd", "base", "VDD", self.out)
        self.assertIn("not set up", str(cm.exception))

    def test_missing_routed_design_and_missing_sdc(self):
        with self.assertRaises(SystemExit) as cm:
            extract_em_segments.run_design("nangate45/gcd", "base", "VDD", self.out)
        self.assertIn("No routed design", str(cm.exception))
        self._results(sdc=False)
        with self.assertRaises(SystemExit) as cm:
            extract_em_segments.run_design("nangate45/gcd", "base", "VDD", self.out)
        self.assertIn("No clock constraints", str(cm.exception))
        self.assertFalse(os.path.exists(self.out))

    def _failing_run(self, net="VSS", scale=1.0, supply="design"):
        def fake_run(cmd, **kwargs):
            self.last_cmd = cmd
            with open(os.path.join(self.out, "ir_report.txt"), "w") as f:
                f.write("a\n[ERROR] net NOPE not found\n")
            return subprocess.CompletedProcess(cmd, 1, "", "")

        with mock.patch.object(extract_em_segments.subprocess, "run", side_effect=fake_run):
            with self.assertRaises(SystemExit) as cm:
                extract_em_segments.run_design("nangate45/gcd", "base", net, self.out, scale, supply)
        with open(os.path.join(self.out, "run.tcl")) as f:
            return str(cm.exception), f.read()

    def test_failed_run_shows_the_tool_log_and_script_reads_the_sdc_after_the_spef(self):
        self._results(sdc=True)
        message, tcl = self._failing_run("VSS")
        self.assertIn("net NOPE not found", message)
        self.assertLess(tcl.index("read_spef"), tcl.index("read_sdc /design/6_final.sdc"))
        self.assertLess(tcl.index("read_sdc"), tcl.index("analyze_power_grid"))
        self.assertIn("analyze_power_grid -net VSS -enable_em", tcl)

    def test_voltage_line_is_written_for_vdd_and_left_out_for_vss(self):
        self._results(sdc=True)
        _, vss = self._failing_run("VSS")
        self.assertNotIn("set_pdnsim_net_voltage", vss)
        _, vdd = self._failing_run("VDD")
        self.assertIn("set_pdnsim_net_voltage -net VDD -voltage 1.1\n", vdd)
        self.assertLess(vdd.index("set_pdnsim_net_voltage"), vdd.index("analyze_power_grid"))

    def test_unknown_net_stops_before_docker(self):
        self._results(sdc=True)
        with mock.patch.object(extract_em_segments.subprocess, "run") as run:
            with self.assertRaises(SystemExit) as cm:
                extract_em_segments.run_design("nangate45/gcd", "base", "NOPE", self.out)
        run.assert_not_called()
        self.assertIn("'NOPE' is not set up", str(cm.exception))
        self.assertFalse(os.path.exists(self.out))

    def test_activity_scale_must_be_above_zero(self):
        self._results(sdc=True)
        for bad in (0, -1.0):
            with self.assertRaises(SystemExit) as cm:
                extract_em_segments.run_design("nangate45/gcd", "base", "VDD", self.out, bad)
            self.assertIn("above 0", str(cm.exception))

    def test_activity_line_sits_between_the_sdc_and_the_power_analysis_and_only_when_scaled(self):
        self._results(sdc=True)
        _, plain = self._failing_run("VDD", 1.0)
        self.assertNotIn("set_power_activity", plain)
        _, scaled = self._failing_run("VDD", 0.5)
        self.assertIn("set_power_activity -input -activity 0.05 -duty 0.5\n", scaled)
        self.assertLess(scaled.index("read_sdc"), scaled.index("set_power_activity"))
        self.assertLess(scaled.index("set_power_activity"), scaled.index("report_power"))
        self.assertLess(scaled.index("report_power"), scaled.index("analyze_power_grid"))
        _, doubled = self._failing_run("VDD", 2.0)
        self.assertIn("-activity 0.2 ", doubled)

    def test_power_report_is_written_to_the_output_folder_for_every_run(self):
        self._results(sdc=True)
        _, tcl = self._failing_run("VDD")
        self.assertIn("report_power -digits 9 > /out/power_report.txt", tcl)

    def test_default_out_dir_names(self):
        names = [os.path.basename(extract_em_segments.default_out_dir("nangate45/gcd", "base", n, s))
                 for n, s in (("VDD", 1.0), ("VSS", 1.0), ("VDD", 0.5), ("VSS", 2.0))]
        self.assertEqual(names, ["nangate45_gcd_base", "nangate45_gcd_base_VSS", "nangate45_gcd_base_act0.5", "nangate45_gcd_base_VSS_act2"])
        self.assertTrue(extract_em_segments.default_out_dir("nangate45/gcd", "base", "VDD", 1.0).endswith("experiments/em/nangate45_gcd_base"))

    def test_default_out_dir_names_for_each_supply(self):
        names = [os.path.basename(extract_em_segments.default_out_dir("nangate45/ibex", "base", "VDD", 1.0, s)) for s in ("design", "nopin", "quad")]
        self.assertEqual(names, ["nangate45_ibex_base", "nangate45_ibex_base_nopin", "nangate45_ibex_base_quad"])
        self.assertEqual(os.path.basename(extract_em_segments.default_out_dir("nangate45/ibex", "base", "VSS", 0.5, "nopin")),
                         "nangate45_ibex_base_VSS_act0.5_nopin")
        self.assertEqual(os.path.basename(extract_em_segments.default_out_dir("nangate45/ibex", "base", "VDD", 1.0)), "nangate45_ibex_base")

    def test_unknown_supply_stops_before_docker(self):
        self._results(sdc=True)
        with mock.patch.object(extract_em_segments.subprocess, "run") as run:
            with self.assertRaises(SystemExit) as cm:
                extract_em_segments.run_design("nangate45/gcd", "base", "VDD", self.out, 1.0, "full")
        run.assert_not_called()
        self.assertIn("--supply must be one of", str(cm.exception))
        self.assertFalse(os.path.exists(self.out))

    def test_scenario_tcl_removes_the_pin_after_the_power_report_and_adds_vsrc_only_for_quad(self):
        self._results(sdc=True)
        _, design = self._failing_run("VDD", 1.0, "design")
        self.assertNotIn("getBTerms", design)
        self.assertNotIn("-vsrc", design)
        for supply in ("design", "nopin", "quad"):
            _, tcl = self._failing_run("VDD", 1.0, supply)
            self.assertIn("write_pg_spice -net VDD", tcl)
            self.assertLess(tcl.index("analyze_power_grid"), tcl.index("write_pg_spice"))
            self.assertTrue(tcl.rstrip().endswith("exit"))
            if supply == "design":
                continue
            self.assertIn("set net [[ord::get_db_block] findNet VDD]; set bts [$net getBTerms]; foreach bt $bts {odb::dbBTerm_destroy $bt}; "
                          'puts "\\[em\\] removed [llength $bts] block pins of VDD"', tcl)
            self.assertLess(tcl.index("report_power"), tcl.index("getBTerms"))
            self.assertLess(tcl.index("getBTerms"), tcl.index("set_pdnsim_net_voltage"))
            self.assertLess(tcl.index("set_pdnsim_net_voltage"), tcl.index("analyze_power_grid"))
            self.assertEqual("-vsrc" in tcl, supply == "quad")
        self.assertIn("analyze_power_grid -net VDD -enable_em -em_outfile /out/em.rpt -vsrc /out/vsrc.loc\n", tcl)
        self.assertIn("write_pg_spice -net VDD -vsrc /out/vsrc.loc /tmp/pg.sp\n", tcl)
        self.assertNotIn("-source_type", tcl)

    def test_container_script_runs_geometry_before_the_analysis_and_builds_vsrc_only_for_quad(self):
        self._results(sdc=True)
        for supply in ("design", "nopin", "quad"):
            self._failing_run("VDD", 1.0, supply)
            script = self.last_cmd[-1]
            self.assertLess(script.index("--geometry"), script.index("/out/run.tcl"))
            self.assertTrue(script.endswith("grep '^V' /tmp/pg.sp > /out/sources.txt && python3 /code/em_solve.py --netlist /tmp/pg.sp "
                                            "--dbu 2000 --out-dir /out > /out/solve.log 2>&1"))
            self.assertEqual("--make-vsrc" in script, supply == "quad")
            if supply == "quad":
                self.assertLess(script.index("--geometry"), script.index("--make-vsrc"))
                self.assertLess(script.index("--make-vsrc"), script.index("/out/run.tcl"))

    def _ok_run(self, supply, removed_line=True, net="VDD", removed=1):
        self.out = os.path.join(self.tmp.name, f"out_{supply}")

        def fake_run(cmd, **kwargs):
            for name in ("em.rpt", "geometry.json", "sources.txt", "via_flow.csv", "solve.json"):
                open(os.path.join(self.out, name), "w").close()
            with open(os.path.join(self.out, "ir_report.txt"), "w") as f:
                f.write(f"[em] removed {removed} block pins of VDD\n" if removed_line else "nothing\n")
            with open(os.path.join(self.out, "vsrc.loc"), "w") as f:
                f.write("17.1400,5.6000,1,1.1\n17.1400,28.0000,1,1.1\n")
            return subprocess.CompletedProcess(cmd, 0, "", "")

        with mock.patch.object(extract_em_segments.subprocess, "run", side_effect=fake_run):
            extract_em_segments.run_design("nangate45/gcd", "base", net, self.out, 1.0, supply)
        with open(os.path.join(self.out, "meta.json")) as f:
            return json.load(f)

    def test_meta_records_supply_pins_removed_points_commands_and_dbu(self):
        self._results(sdc=True)
        design = self._ok_run("design")
        self.assertEqual((design["supply"], design["pins_removed"], design["vsrc_points_um"], design["supply_commands"], design["dbu"]),
                         ("design", 0, None, [], 2000))
        nopin = self._ok_run("nopin")
        self.assertEqual((nopin["supply"], nopin["pins_removed"], nopin["vsrc_points_um"], len(nopin["supply_commands"])), ("nopin", 1, None, 1))
        quad = self._ok_run("quad")
        self.assertEqual((quad["supply"], quad["pins_removed"], quad["vsrc_points_um"]), ("quad", 1, [[17.14, 5.6], [17.14, 28.0]]))
        self.assertEqual(len(quad["supply_commands"]), 1)
        self.assertEqual(quad["solve"], "pg_spice")
        self.assertIn("odb::dbBTerm_destroy", quad["supply_commands"][0])
        self.assertNotIn("analyze_power_grid", quad["supply_commands"][0])

    def test_nopin_is_refused_for_a_design_without_the_pin_and_leaves_no_files(self):
        self._results(sdc=True)
        with self.assertRaises(SystemExit) as cm:
            self._ok_run("nopin", removed=0)
        self.assertIn("has no VDD pin", str(cm.exception))
        self.assertFalse(os.path.exists(self.out))

    def test_quad_is_still_allowed_for_a_design_without_the_pin(self):
        self._results(sdc=True)
        quad = self._ok_run("quad", removed=0)
        self.assertEqual((quad["supply"], quad["pins_removed"]), ("quad", 0))

    def test_a_refused_nopin_run_keeps_files_that_are_not_its_own(self):
        self._results(sdc=True)
        self.out = os.path.join(self.tmp.name, "out_nopin")
        os.makedirs(self.out)
        with open(os.path.join(self.out, "notes.txt"), "w") as f:
            f.write("mine")
        with self.assertRaises(SystemExit):
            self._ok_run("nopin", removed=0)
        self.assertEqual(os.listdir(self.out), ["notes.txt"])

    def test_a_pin_removing_run_without_the_removed_line_fails_loudly(self):
        self._results(sdc=True)
        with self.assertRaises(SystemExit) as cm:
            self._ok_run("nopin", removed_line=False)
        self.assertIn("pin removal did not run", str(cm.exception))

    def test_the_guard_refuses_a_different_supply_and_leaves_every_file_unchanged(self):
        self._results(sdc=True)
        cases = (({}, "nopin"), ({"supply": "nopin"}, "design"), ({"supply": "nopin"}, "quad"), ({"supply": "quad"}, "nopin"))
        for held, supply in cases:
            files = self._held_run(**held)
            with mock.patch.object(extract_em_segments.subprocess, "run") as run:
                with self.assertRaises(SystemExit) as cm:
                    extract_em_segments.run_design("nangate45/gcd", "base", "VDD", self.out, 1.0, supply)
            run.assert_not_called()
            self.assertIn(f"supply {supply}", str(cm.exception))
            for name, text in files.items():
                with open(os.path.join(self.out, name)) as f:
                    self.assertEqual(f.read(), text)
            shutil.rmtree(self.out)

    def test_old_meta_without_supply_may_be_repeated_as_design(self):
        self._results(sdc=True)
        self._held_run()
        failed = subprocess.CompletedProcess([], 1, "", "")
        with mock.patch.object(extract_em_segments.subprocess, "run", return_value=failed):
            with self.assertRaises(SystemExit) as cm:
                extract_em_segments.run_design("nangate45/gcd", "base", "VDD", self.out, 1.0, "design")
        self.assertIn("Extraction failed", str(cm.exception))

    def test_a_failed_run_also_removes_stale_sources_and_vsrc(self):
        self._results(sdc=True)
        os.makedirs(self.out)
        names = ("sources.txt", "vsrc.loc", "via_flow.csv", "solve.json", "solve.log")
        for name in names:
            open(os.path.join(self.out, name), "w").close()
        failed = subprocess.CompletedProcess([], 1, "", "")
        with mock.patch.object(extract_em_segments.subprocess, "run", return_value=failed):
            with self.assertRaises(SystemExit):
                extract_em_segments.run_design("nangate45/gcd", "base", "VDD", self.out)
        self.assertFalse(any(os.path.exists(os.path.join(self.out, n)) for n in names))

    def _held_run(self, **meta):
        os.makedirs(self.out)
        base = {"design": "nangate45/gcd", "tag": "base", "net": "VDD", "voltage": 1.1}
        base.update(meta)
        files = {"meta.json": json.dumps(base), "em.rpt": "rows", "ir_report.txt": "report", "power_report.txt": "power",
                 "geometry.json": "{}", "ranking.json": "{}", "report.html": "<html>", "run.tcl": "old"}
        for name, text in files.items():
            with open(os.path.join(self.out, name), "w") as f:
                f.write(text)
        return files

    def test_overwrite_guard_keeps_every_file_of_a_different_net_or_scale(self):
        self._results(sdc=True)
        files = self._held_run()
        for net, scale in (("VSS", 1.0), ("VDD", 0.5)):
            with mock.patch.object(extract_em_segments.subprocess, "run") as run:
                with self.assertRaises(SystemExit) as cm:
                    extract_em_segments.run_design("nangate45/gcd", "base", net, self.out, scale)
            run.assert_not_called()
            self.assertIn("holds nangate45/gcd base net VDD activity scale 1", str(cm.exception))
            self.assertIn(f"net {net} activity scale {scale:g}", str(cm.exception))
            for name, text in files.items():
                with open(os.path.join(self.out, name)) as f:
                    self.assertEqual(f.read(), text)

    def test_overwrite_guard_also_checks_design_and_tag(self):
        self._results(sdc=True)
        self._held_run(tag="other")
        with self.assertRaises(SystemExit):
            extract_em_segments.run_design("nangate45/gcd", "base", "VDD", self.out)
        self.assertTrue(os.path.exists(os.path.join(self.out, "meta.json")))

    def test_the_same_run_may_be_repeated_and_old_meta_counts_as_vdd_at_scale_one(self):
        self._results(sdc=True)
        self._held_run()
        failed = subprocess.CompletedProcess([], 1, "", "")
        with mock.patch.object(extract_em_segments.subprocess, "run", return_value=failed):
            with self.assertRaises(SystemExit) as cm:
                extract_em_segments.run_design("nangate45/gcd", "base", "VDD", self.out)
        self.assertIn("Extraction failed", str(cm.exception))
        self.assertFalse(os.path.exists(os.path.join(self.out, "meta.json")))

    def test_meta_records_net_type_voltages_and_scale(self):
        self._results(sdc=True)

        def fake_run(cmd, **kwargs):
            for name in ("em.rpt", "ir_report.txt", "geometry.json", "sources.txt", "via_flow.csv", "solve.json"):
                open(os.path.join(self.out, name), "w").close()
            return subprocess.CompletedProcess(cmd, 0, "", "")

        with mock.patch.object(extract_em_segments.subprocess, "run", side_effect=fake_run):
            extract_em_segments.run_design("nangate45/gcd", "base", "VSS", self.out, 0.5)
        with open(os.path.join(self.out, "meta.json")) as f:
            meta = json.load(f)
        self.assertEqual((meta["net"], meta["net_type"], meta["net_voltage"], meta["supply_voltage"], meta["voltage"]),
                         ("VSS", "ground", 0.0, 1.1, 1.1))
        self.assertEqual((meta["activity_scale"], meta["activity_command"]), (0.5, "set_power_activity -input -activity 0.05 -duty 0.5"))
        self.assertIn("tech_lef", meta)

    def test_failed_run_removes_stale_outputs_from_an_earlier_extraction(self):
        self._results(sdc=True)
        os.makedirs(self.out)
        stale = ("meta.json", "ranking.json", "report.html", "em.rpt", "geometry.json", "run.tcl", "power_report.txt")
        for name in stale:
            open(os.path.join(self.out, name), "w").close()
        with open(os.path.join(self.out, "meta.json"), "w") as f:
            json.dump({"design": "nangate45/gcd", "tag": "base", "net": "VDD"}, f)
        failed = subprocess.CompletedProcess([], 1, "", "")
        with mock.patch.object(extract_em_segments.subprocess, "run", return_value=failed):
            with self.assertRaises(SystemExit):
                extract_em_segments.run_design("nangate45/gcd", "base", "VDD", self.out)
        left = [n for n in stale if os.path.exists(os.path.join(self.out, n)) and os.path.getsize(os.path.join(self.out, n)) == 0]
        self.assertEqual(left, [])
        self.assertFalse(any(os.path.exists(os.path.join(self.out, n)) for n in ("meta.json", "ranking.json", "report.html")))

    def test_out_dir_inside_a_protected_folder_is_refused_from_any_working_directory(self):
        self._results(sdc=True)
        flow = em_core.FLOW_DIR
        targets = [os.path.join(flow, "results", "nangate45", "gcd", "x"), os.path.join(flow, "platforms", "x"),
                   os.path.join(em_core.CONGESTION_DIR, "data", "x"), os.path.join(em_core.CONGESTION_DIR, "checkpoints", "x")]
        for cwd in (self.tmp.name, os.path.dirname(flow), flow):
            os.chdir(cwd)
            for target in targets:
                with mock.patch.object(extract_em_segments.subprocess, "run") as run:
                    with self.assertRaises(SystemExit) as cm:
                        extract_em_segments.run_design("nangate45/gcd", "base", "VDD", target)
                run.assert_not_called()
                self.assertIn("--out-dir", str(cm.exception))
                self.assertIn("never writes to", str(cm.exception))
        self.assertFalse(os.path.exists(os.path.join(flow, "results", "nangate45", "gcd", "x")))

    def test_corrupt_meta_in_the_out_dir_is_a_one_line_message_and_changes_nothing(self):
        self._results(sdc=True)
        files = self._held_run()
        files["meta.json"] = "{not json"
        with open(os.path.join(self.out, "meta.json"), "w") as f:
            f.write(files["meta.json"])
        with mock.patch.object(extract_em_segments.subprocess, "run") as run:
            with self.assertRaises(SystemExit) as cm:
                extract_em_segments.run_design("nangate45/gcd", "base", "VDD", self.out)
        run.assert_not_called()
        msg = str(cm.exception)
        self.assertIn(os.path.join(self.out, "meta.json"), msg)
        self.assertNotIn("\n", msg)
        for name, text in files.items():
            with open(os.path.join(self.out, name)) as f:
                self.assertEqual(f.read(), text)

    def test_tail_keeps_the_last_lines_and_names_a_missing_file(self):
        p = os.path.join(self.tmp.name, "log.txt")
        with open(p, "w") as f:
            f.write("".join(f"line{i}\n" for i in range(20)))
        self.assertEqual(extract_em_segments._tail(p, 2), "line18\nline19")
        self.assertIn("was not written", extract_em_segments._tail(os.path.join(self.tmp.name, "none.txt")))


def _psm(x=70.0, y=70.0, size=35.0, factor="3x"):
    return (f"[INFO PSM-0073] Using bump pattern with x-pitch {x:.4f}um, y-pitch {y:.4f}um, and size {size:.4f}um with an "
            f"reduction factor of {factor}.\n")


class TestBumpExtraction(unittest.TestCase):
    setUp = TestExtractErrors.setUp
    _results = TestExtractErrors._results

    def _run(self, pitch, size, supply="bumps", returncode=1, ir_text=""):
        def fake_run(cmd, **kwargs):
            for name in ("em.rpt", "geometry.json", "sources.txt", "via_flow.csv", "solve.json"):
                open(os.path.join(self.out, name), "w").close()
            with open(os.path.join(self.out, "ir_report.txt"), "w") as f:
                f.write(ir_text)
            return subprocess.CompletedProcess(cmd, returncode, "", "")

        with mock.patch.object(extract_em_segments.subprocess, "run", side_effect=fake_run):
            extract_em_segments.run_design("nangate45/gcd", "base", "VDD", self.out, 1.0, supply, pitch, size)

    def _meta(self):
        with open(os.path.join(self.out, "meta.json")) as f:
            return json.load(f)

    def test_settings_sit_after_pin_removal_and_voltage_and_before_the_analysis(self):
        self._results(sdc=True)
        with self.assertRaises(SystemExit):
            self._run(40.0, 20.0)
        with open(os.path.join(self.out, "run.tcl")) as f:
            tcl = f.read()
        settings = "set_pdnsim_source_settings -bump_dx 40 -bump_dy 40 -bump_size 20\n"
        self.assertIn(settings, tcl)
        self.assertLess(tcl.index("getBTerms"), tcl.index("set_pdnsim_net_voltage"))
        self.assertLess(tcl.index("set_pdnsim_net_voltage"), tcl.index(settings))
        self.assertLess(tcl.index(settings), tcl.index("analyze_power_grid"))
        self.assertLess(tcl.index("analyze_power_grid"), tcl.index("write_pg_spice"))
        self.assertNotIn("-source_type", tcl)

    def test_other_supplies_get_no_settings_line(self):
        self._results(sdc=True)
        for supply in ("design", "nopin", "quad"):
            with self.assertRaises(SystemExit):
                self._run(None, None, supply)
            with open(os.path.join(self.out, "run.tcl")) as f:
                self.assertNotIn("set_pdnsim_source_settings", f.read())

    def test_bad_bump_arguments_stop_before_docker(self):
        self._results(sdc=True)
        cases = (("bumps", None, None, "needs both"), ("bumps", 70.0, None, "needs both"), ("bumps", None, 35.0, "needs both"),
                 ("bumps", 0.0, 35.0, "above 0"), ("bumps", 70.0, -1.0, "above 0"), ("nopin", 70.0, None, "only to --supply bumps"),
                 ("design", None, 35.0, "only to --supply bumps"), ("quad", 70.0, 35.0, "only to --supply bumps"),
                 ("bumps", 35.0, 17.5, "whole numbers"), ("bumps", 70.5, 35.0, "whole numbers"),
                 ("bumps", float("inf"), 35.0, "whole numbers"))
        for supply, pitch, size, words in cases:
            with mock.patch.object(extract_em_segments.subprocess, "run") as run:
                with self.assertRaises(SystemExit) as cm:
                    extract_em_segments.run_design("nangate45/gcd", "base", "VDD", self.out, 1.0, supply, pitch, size)
            run.assert_not_called()
            self.assertIn(words, str(cm.exception))
            self.assertFalse(os.path.exists(self.out))

    def test_folder_names_carry_pitch_and_size(self):
        names = [os.path.basename(extract_em_segments.default_out_dir("nangate45/ibex", "base", "VDD", 1.0, "bumps", p, s))
                 for p, s in ((35.0, 17.5), (280.0, 140.0), (70.0, 20.0))]
        self.assertEqual(names, ["nangate45_ibex_base_bumps35s17.5", "nangate45_ibex_base_bumps280s140", "nangate45_ibex_base_bumps70s20"])

    def test_meta_records_the_bumps_and_zero_removed_pins_are_allowed(self):
        self._results(sdc=True)
        self._run(70.0, 35.0, returncode=0, ir_text="[em] removed 0 block pins of VDD\n" + _psm() + _psm())
        meta = self._meta()
        self.assertEqual((meta["supply"], meta["pins_removed"], meta["bump_pitch_um"], meta["bump_size_um"]), ("bumps", 0, 70.0, 35.0))
        self.assertEqual(meta["bump_reported"]["lines"][1], {"x_pitch_um": 70.0, "y_pitch_um": 70.0, "size_um": 35.0, "reduction": "3x"})
        self.assertTrue(meta["bump_reported"]["honoured"])
        self.assertEqual(len(meta["supply_commands"]), 2)

    def test_other_supplies_keep_their_meta_keys(self):
        self._results(sdc=True)
        self._run(None, None, "design", returncode=0)
        self.assertFalse([k for k in self._meta() if k.startswith("bump")])

    def test_unreported_bumps_fail_and_write_no_meta(self):
        self._results(sdc=True)
        with self.assertRaises(SystemExit) as cm:
            self._run(70.0, 35.0, returncode=0, ir_text="[em] removed 1 block pins of VDD\n" + _psm() + _psm(140, 140, 70))
        message = str(cm.exception)
        self.assertIn("pitch 70 um, size 35 um", message)
        self.assertIn("x-pitch 140.0 um", message)
        self.assertFalse(os.path.exists(os.path.join(self.out, "meta.json")))

    def test_check_bump_lines_match_mismatch_missing_and_disagreeing(self):
        check = extract_em_segments.check_bump_lines
        self.assertTrue(check(_psm() + "other\n" + _psm(), 70, 35)["honoured"])
        for text in (_psm(140, 70, 35), _psm(70, 140, 35), _psm(70, 70, 70), "nothing\n", _psm() + _psm(size=70),
                     _psm() + "[WARNING PSM-0073] something else\n"):
            self.assertFalse(check(text, 70, 35)["honoured"], text)
        self.assertEqual(check("nothing\n", 70, 35)["lines"], [])
        self.assertEqual([line["size_um"] for line in check(_psm() + _psm(size=70), 70, 35)["lines"]], [35.0, 70.0])
        self.assertTrue(check(_psm(35, 35, 17.5) * 2, 35, 17.5)["honoured"])

    def test_one_psm_line_is_not_enough(self):
        self.assertFalse(extract_em_segments.check_bump_lines(_psm(), 70, 35)["honoured"])
        self._results(sdc=True)
        with self.assertRaises(SystemExit) as cm:
            self._run(70.0, 35.0, returncode=0, ir_text="[em] removed 1 block pins of VDD\n" + _psm())
        self.assertIn("at least two PSM-0073 lines", str(cm.exception))
        self.assertFalse(os.path.exists(os.path.join(self.out, "meta.json")))

    def _hold(self, **meta):
        os.makedirs(self.out)
        with open(os.path.join(self.out, "meta.json"), "w") as f:
            json.dump(dict({"design": "nangate45/gcd", "tag": "base", "net": "VDD"}, **meta), f)

    def test_the_guard_refuses_another_pitch_or_size(self):
        self._results(sdc=True)
        self._hold(supply="bumps", bump_pitch_um=70.0, bump_size_um=35.0)
        for pitch, size in ((140.0, 35.0), (70.0, 17.0)):
            with mock.patch.object(extract_em_segments.subprocess, "run") as run:
                with self.assertRaises(SystemExit) as cm:
                    extract_em_segments.run_design("nangate45/gcd", "base", "VDD", self.out, 1.0, "bumps", pitch, size)
            run.assert_not_called()
            self.assertIn("supply bumps 70/35 um", str(cm.exception))
            self.assertIn(f"supply bumps {pitch:g}/{size:g} um", str(cm.exception))
            self.assertEqual(os.listdir(self.out), ["meta.json"])

    def test_the_same_bumps_and_old_meta_without_bump_keys_may_be_repeated(self):
        self._results(sdc=True)
        for held, supply, pitch, size in (({"supply": "bumps", "bump_pitch_um": 70.0, "bump_size_um": 35.0}, "bumps", 70.0, 35.0),
                                          ({"supply": "nopin"}, "nopin", None, None)):
            self._hold(**held)
            with self.assertRaises(SystemExit) as cm:
                self._run(pitch, size, supply)
            self.assertIn("Extraction failed", str(cm.exception))
            shutil.rmtree(self.out)


class TestBumpSentence(unittest.TestCase):
    SOURCES = {"total": 16, "by_layer": {"metal7": 16},
               "points_um": [["metal7", x, 33.4] for x in (21.14, 29.14, 37.14, 45.14)] + [["metal7", 105.14, 168.4]]}

    def _bumps(self, lines, removed=1):
        r = _result({"metal7": {"total": 11, "nonzero": 11}}, name="nangate45/ibex", supply="bumps", pins_removed=removed,
                    sources=self.SOURCES)
        r["design"].update(bump_pitch_um=70.0, bump_size_um=35.0)
        r["assumptions"]["bump_reported"] = extract_em_segments.check_bump_lines(lines, 70, 35)
        return r

    def test_reported_equal_to_requested(self):
        self.assertEqual(em_ranking.supply_sentence(self._bumps(_psm() + _psm())), (
            "What-if supply layout: the design's own VDD pin was removed (1 removed) and PDNSim was told to use bumps of 70 um pitch "
            "and 35 um size; it reported 70/35 with a reduction factor of 3x. PDNSim kept only some bump sites (its 'reduction "
            "factor of 3x'), so 2 bumps were used; 16 nodes on metal7 were supply points (counted from PDNSim's exported circuit). "
            "This is a what-if, not a real pad or bump layout; it says nothing about which layout is right."))

    def test_one_bump_is_singular_and_no_circuit_claims_no_count(self):
        r = self._bumps(_psm() * 2)
        r["assumptions"]["sources"] = dict(self.SOURCES, points_um=[["metal7", 1.0, 1.0]])
        self.assertIn("so 1 bump was used;", em_ranking.supply_sentence(r))
        r["assumptions"]["sources"] = None
        self.assertNotIn("kept only some", em_ranking.supply_sentence(r))

    def test_high_drop_warning_is_added_above_the_limit_for_any_supply(self):
        self.assertIsNone(em_ranking.high_drop_warning(None))
        self.assertIsNone(em_ranking.high_drop_warning(em_ranking.HIGH_DROP_PCT))
        for supply in ("design", "nopin", "quad"):
            design = synthetic_design()
            design["meta"] = dict(design["meta"], supply=supply, pins_removed=1, vsrc_points_um=None)
            design["ir_summary"] = {"worst_drop_v": 0.2, "drop_pct": 18.94, "max_current_a": 1e-3}
            self.assertEqual(em_ranking.rank(design, np.zeros((64, 64)))["answers"][0], (
                "Worst IR drop here is 18.94%: cells this far below supply would not run at the assumed power, and PDNSim's solve "
                "keeps the loads fixed regardless, so the currents and the ranking in this run describe an unworkable supply, not a "
                "design that could operate."))
            design["ir_summary"]["drop_pct"] = 1.02
            self.assertNotIn("unworkable", " ".join(em_ranking.rank(design, np.zeros((64, 64)))["answers"]))

    def test_mismatch_says_so_and_cautions(self):
        text = em_ranking.supply_sentence(self._bumps(_psm() + _psm(140, 140, 70)))
        self.assertIn("it reported 70/35, 140/70, which is not what was requested", text)
        self.assertIn("Treat this run with caution.", text)
        self.assertNotIn("reduction factor", text)
        self.assertTrue(text.endswith(em_ranking.WHAT_IF_END))

    def test_no_line_says_so_and_cautions(self):
        text = em_ranking.supply_sentence(self._bumps(""))
        self.assertIn("it printed no bump pattern line", text)
        self.assertIn("Treat this run with caution.", text)
        self.assertTrue(text.endswith(em_ranking.WHAT_IF_END))

    def test_a_design_without_the_pin_claims_no_removal(self):
        text = em_ranking.supply_sentence(self._bumps(_psm(), removed=0))
        self.assertIn("the design has no VDD pin, so none was removed, and PDNSim was told", text)
        self.assertNotIn("0 removed", text)

    def test_dependence_sentence_and_reviewer_notes_treat_bumps_as_a_what_if(self):
        r = self._bumps(_psm())
        self.assertIn("pin removed and bumps at 70 um pitch", em_ranking.supply_dependence_sentence(r))
        self.assertIn("with the bumps what-if supply", em_ranking.pin_link_caveat(r))
        self.assertIn("at default activity with the design's own supply", em_ranking.balance_note(r))

    def test_rank_carries_the_bump_fields_only_for_bumps(self):
        design = synthetic_design()
        plain = em_ranking.rank(design, np.zeros((64, 64)))
        self.assertNotIn("bump_pitch_um", plain["design"])
        self.assertNotIn("bump_reported", plain["assumptions"])
        design["meta"] = dict(design["meta"], supply="bumps", pins_removed=1, bump_pitch_um=70.0, bump_size_um=35.0,
                              bump_reported=extract_em_segments.check_bump_lines(_psm(), 70, 35))
        out = em_ranking.rank(design, np.zeros((64, 64)))
        self.assertEqual((out["design"]["bump_pitch_um"], out["design"]["bump_size_um"]), (70.0, 35.0))
        self.assertIn("it reported 70/35", " ".join(out["answers"]))


class TestBumpInterval(unittest.TestCase):
    setUp = TestExtractErrors.setUp
    _results = TestExtractErrors._results
    _meta = TestBumpExtraction._meta
    _hold = TestBumpExtraction._hold

    def _run(self, interval, ir_text="", returncode=1):
        def fake_run(cmd, **kwargs):
            for name in ("em.rpt", "geometry.json", "sources.txt", "via_flow.csv", "solve.json"):
                open(os.path.join(self.out, name), "w").close()
            with open(os.path.join(self.out, "ir_report.txt"), "w") as f:
                f.write(ir_text)
            return subprocess.CompletedProcess(cmd, returncode, "", "")

        with mock.patch.object(extract_em_segments.subprocess, "run", side_effect=fake_run):
            extract_em_segments.run_design("nangate45/gcd", "base", "VDD", self.out, 1.0, "bumps", 70.0, 35.0, interval)

    def test_the_interval_is_added_to_the_settings_line_only_when_given(self):
        self._results(sdc=True)
        line = "set_pdnsim_source_settings -bump_dx 70 -bump_dy 70 -bump_size 35"
        for interval, expected in ((1, line + " -bump_interval 1\n"), (None, line + "\n")):
            with self.assertRaises(SystemExit):
                self._run(interval)
            with open(os.path.join(self.out, "run.tcl")) as f:
                tcl = f.read()
            self.assertIn(expected, tcl)
            self.assertEqual("-bump_interval" in tcl, interval is not None)

    def test_meta_records_the_interval_only_when_given(self):
        self._results(sdc=True)
        ir = "[em] removed 1 block pins of VDD\n" + _psm(factor="1x") * 2
        self._run(1, ir, 0)
        meta = self._meta()
        self.assertEqual(meta["bump_interval"], 1)
        self.assertEqual(meta["supply_commands"][1], "set_pdnsim_source_settings -bump_dx 70 -bump_dy 70 -bump_size 35 -bump_interval 1")
        shutil.rmtree(self.out)
        self._run(None, ir, 0)
        self.assertNotIn("bump_interval", self._meta())

    def test_the_factor_1x_line_is_held_to_the_same_pitch_size_and_line_count(self):
        check = extract_em_segments.check_bump_lines
        good = _psm(factor="1x")
        self.assertTrue(check(good * 2, 70, 35)["honoured"])
        self.assertEqual(check(good * 2, 70, 35)["lines"][0]["reduction"], "1x")
        for text in (good, good + _psm(140, 70, 35, "1x"), good + _psm(70, 140, 35, "1x"), good + _psm(size=70, factor="1x"),
                     good + "[INFO PSM-0073] Using bump pattern\n"):
            self.assertFalse(check(text, 70, 35)["honoured"], text)

    def test_bad_intervals_stop_before_docker(self):
        self._results(sdc=True)
        cases = [("bumps", 0, "whole number above 0"), ("bumps", -1, "whole number above 0"), ("bumps", 1.5, "whole number above 0"),
                 ("bumps", 1.0, "whole number above 0"), ("bumps", True, "whole number above 0")]
        cases += [(supply, 1, "--bump-interval applies only to --supply bumps") for supply in ("design", "nopin", "quad")]
        for supply, interval, words in cases:
            size = (70.0, 35.0) if supply == "bumps" else (None, None)
            with mock.patch.object(extract_em_segments.subprocess, "run") as run:
                with self.assertRaises(SystemExit) as cm:
                    extract_em_segments.run_design("nangate45/gcd", "base", "VDD", self.out, 1.0, supply, *size, interval)
            run.assert_not_called()
            self.assertIn(words, str(cm.exception))
            self.assertFalse(os.path.exists(self.out))

    def test_the_command_line_refuses_an_interval_that_is_not_an_integer(self):
        argv = ["x", "--design", "nangate45/gcd", "--supply", "bumps", "--bump-pitch", "70", "--bump-size", "35", "--bump-interval", "1.5"]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(sys, "stderr"), \
                mock.patch.object(extract_em_segments, "run_design") as run:
            with self.assertRaises(SystemExit):
                extract_em_segments.main()
        run.assert_not_called()

    def test_the_folder_name_carries_the_interval_after_the_bumps(self):
        def name(*interval):
            return os.path.basename(extract_em_segments.default_out_dir("nangate45/ibex", "base", "VDD", 1.0, "bumps", 140.0, 70.0,
                                                                        *interval))

        self.assertEqual((name(1), name(3), name()), ("nangate45_ibex_base_bumps140s70_i1", "nangate45_ibex_base_bumps140s70_i3",
                                                      "nangate45_ibex_base_bumps140s70"))

    def test_the_guard_refuses_another_interval(self):
        self._results(sdc=True)
        bumps = {"supply": "bumps", "bump_pitch_um": 70.0, "bump_size_um": 35.0}
        for held, interval in (({"bump_interval": 1}, None), ({"bump_interval": 1}, 3), ({}, 1)):
            self._hold(**bumps, **held)
            with mock.patch.object(extract_em_segments.subprocess, "run") as run:
                with self.assertRaises(SystemExit) as cm:
                    extract_em_segments.run_design("nangate45/gcd", "base", "VDD", self.out, 1.0, "bumps", 70.0, 35.0, interval)
            run.assert_not_called()
            self.assertIn("holds", str(cm.exception))
            self.assertIn("interval", str(cm.exception))
            self.assertEqual(os.listdir(self.out), ["meta.json"])
            shutil.rmtree(self.out)
        self._hold(**bumps, bump_interval=1)
        with self.assertRaises(SystemExit) as cm:
            self._run(1)
        self.assertIn("Extraction failed", str(cm.exception))


def _node_rows(nodes, layer="metal7"):
    return [{"layer0": layer, "x0": x, "y0": y, "layer1": "metal6", "x1": x, "y1": y, "current_a": 1e-6} for x, y in nodes]


class TestBumpSiteCheck(unittest.TestCase):
    # 100 um die, pitch 40 and size 20: sites at 20, 60 and 100 (on the die edge), 1.4 um wide horizontal top straps
    XS = (14.0, 22.0, 38.0, 62.0, 98.0)

    def _check(self, strap_ys, expected, pitch=40.0, die=100.0, nodes_x=XS, nodes=None):
        geometry = {"die": [0.0, 0.0, die, die], "wires": [["metal1", 0.0, 0.0, die, 1.0]]
                    + [["metal7", 0.0, y - 0.7, die, y + 0.7] for y in strap_ys]}
        rows = _node_rows(nodes if nodes is not None else [(x, y) for y in strap_ys for x in nodes_x]) + _node_rows([(20.0, 40.0)], "metal5")
        return em_core.bump_site_check(geometry, rows, [["metal7", x, y] for x, y in expected], pitch, 20.0)

    def test_nodes_inside_the_square_on_overlapping_straps(self):
        expected = [(x, y) for x in (14.0, 22.0, 62.0, 98.0) for y in (20.0, 60.0, 100.0)]
        out = self._check((20.0, 60.0, 100.0), expected)
        self.assertEqual(out, {"sites": 9, "confirmed": True, "not_predicted": 0, "not_exported": 0, "any_inside": True,
                               "strap_nearest": 0, "no_strap_um": []})

    def test_a_strap_overlapping_by_its_metal_only_gives_its_nodes_nearest_the_centre(self):
        # centre line 30.5 is outside the square [10, 30] of the site at 20, but the metal starts at 29.8
        out = self._check((20.0, 30.5), [(22.0, 20.0), (22.0, 30.5)], die=40.0, nodes_x=(2.0, 22.0, 38.0))
        self.assertEqual((out["sites"], out["confirmed"], out["strap_nearest"], out["no_strap_um"]), (1, True, 1, []))
        without = self._check((20.0, 30.5), [(22.0, 20.0)], die=40.0, nodes_x=(2.0, 22.0, 38.0))
        self.assertEqual((without["confirmed"], without["not_exported"], without["not_predicted"]), (False, 1, 0))

    def test_a_site_no_strap_overlaps_gets_the_single_nearest_node(self):
        out = self._check((32.0, 4.0), [(22.0, 32.0)], die=40.0, nodes_x=(2.0, 22.0, 38.0))
        self.assertEqual((out["confirmed"], out["any_inside"], out["strap_nearest"], out["no_strap_um"]), (True, False, 0, [2.0]))
        self.assertFalse(self._check((32.0, 4.0), [(22.0, 32.0), (22.0, 4.0)], die=40.0, nodes_x=(2.0, 22.0, 38.0))["confirmed"])

    def test_a_site_centred_off_the_die_is_not_used_even_when_its_square_overlaps(self):
        # die 55: the site at 60 has its square [50, 70] on the die and its centre off it
        out = self._check((20.0,), [(22.0, 20.0)], die=55.0, nodes_x=(22.0, 52.0))
        self.assertEqual((out["sites"], out["confirmed"]), (1, True))
        off = self._check((20.0,), [(22.0, 20.0), (52.0, 20.0)], die=55.0, nodes_x=(22.0, 52.0))
        self.assertEqual((off["confirmed"], off["not_predicted"]), (False, 1))

    def test_a_mismatch_is_counted_both_ways_and_empty_inputs_are_not_confirmed(self):
        out = self._check((20.0,), [(38.0, 20.0)], die=40.0, nodes_x=(22.0, 38.0))
        self.assertEqual((out["confirmed"], out["not_predicted"], out["not_exported"]), (False, 1, 1))
        self.assertFalse(self._check((20.0,), [], die=40.0, nodes=[])["confirmed"])
        self.assertFalse(self._check((20.0,), [], die=10.0, pitch=40.0)["confirmed"])
        below = em_core.bump_site_check({"die": [0, 0, 40, 40], "wires": [["metal7", 0, 19, 40, 21]]}, _node_rows([(22.0, 20.0)]),
                                        [["metal6", 22.0, 20.0]], 40.0, 20.0)
        self.assertFalse(below["confirmed"])

    def test_the_rule_is_applied_only_to_interval_1_runs_with_supply_nodes(self):
        geometry = {"die": [0, 0, 40, 40], "wires": [["metal7", 0, 19.3, 40, 20.7]]}
        rows, sources = _node_rows([(22.0, 20.0)]), {"points_um": [["metal7", 22.0, 20.0]]}
        meta = {"bump_pitch_um": 40.0, "bump_size_um": 20.0}
        self.assertTrue(em_core.interval_site_check(dict(meta, bump_interval=1), geometry, rows, sources)["confirmed"])
        self.assertIsNone(em_core.interval_site_check(dict(meta, bump_interval=3), geometry, rows, sources))
        self.assertIsNone(em_core.interval_site_check(meta, geometry, rows, sources))
        self.assertIsNone(em_core.interval_site_check(dict(meta, bump_interval=1), geometry, rows, None))


class TestBumpIntervalSentence(unittest.TestCase):
    HEAD = "Bump sites are at pitch x (i + 1/2) with centres on the die"

    def _text(self, check, interval=1):
        r = TestBumpSentence._bumps(TestBumpSentence(), _psm(factor=f"{interval}x") * 2)
        r["design"]["bump_interval"] = interval
        r["assumptions"]["bump_sites"] = check
        return em_ranking.supply_sentence(r)

    def _site(self, sites=36, confirmed=True, missing=0, extra=0, inside=True, nearest=0, no_strap=()):
        return {"sites": sites, "confirmed": confirmed, "not_predicted": missing, "not_exported": extra, "any_inside": inside,
                "strap_nearest": nearest, "no_strap_um": list(no_strap)}

    def test_a_confirmed_run_states_the_rule_with_only_the_parts_that_occur(self):
        self.assertIn("and 35 um size with a bump interval of 1; it reported 70/35 with a reduction factor of 1x. " + self.HEAD +
                      ". PDNSim tied supply nodes to every one of them (36 of 36 sites). This rule was inferred from the exported "
                      "circuit, not from PDNSim's source, and it reproduces this run's supply-node set exactly: nodes inside the square "
                      "on each top-layer strap that overlaps it; the single nearest top-layer node when no strap overlaps the square "
                      "(2 sites, 1.6 um outside). 16 nodes on metal7 were supply points", self._text(self._site(no_strap=[1.6, 1.6])))
        text = self._text(self._site(nearest=3))
        self.assertIn("overlaps it; the strap's nearest node when none lies inside. 16 nodes", text)
        self.assertNotIn("no strap overlaps", text)
        text = self._text(self._site(1))
        self.assertIn("(1 of 1 site)", text)
        self.assertNotIn("nearest", text)
        self.assertIn("(1 site, 0.5 um outside)", self._text(self._site(no_strap=[0.5])))
        self.assertIn("(2 sites, 0.5 to 2.6 um outside)", self._text(self._site(no_strap=[2.6, 0.5])))

    def test_a_mismatch_is_not_confirmed(self):
        text = self._text(self._site(confirmed=False, missing=2, extra=5))
        self.assertIn("(36 sites). The rule inferred from the exported circuit, not from PDNSim's source, does not reproduce this run's "
                      "supply-node set (2 exported nodes not predicted, 5 predicted nodes not exported), so it is not confirmed that "
                      "every site was kept.", text)
        self.assertNotIn("every one of them", text)
        self.assertNotIn("kept only some", text)

    def test_other_intervals_and_a_missing_circuit_claim_nothing(self):
        for text, words in ((self._text(None, 3), "checked only for bump interval 1"), (self._text(None), "could not run")):
            self.assertIn(words, text)
            self.assertNotIn("every one of them", text)
            self.assertNotIn("kept only some", text)

    def test_rank_carries_the_fields_only_with_an_interval(self):
        design = synthetic_design()
        design["meta"] = dict(design["meta"], supply="bumps", pins_removed=1, bump_pitch_um=70.0, bump_size_um=35.0)
        out = em_ranking.rank(design, np.zeros((64, 64)))
        self.assertNotIn("bump_interval", out["design"])
        self.assertNotIn("bump_sites", out["assumptions"])
        design["meta"]["bump_interval"] = 1
        design["bump_sites"] = self._site()
        out = em_ranking.rank(design, np.zeros((64, 64)))
        self.assertEqual((out["design"]["bump_interval"], out["assumptions"]["bump_sites"]), (1, self._site()))


class TestQuadPoints(unittest.TestCase):
    def _geometry(self, wires):
        return {"die": [0, 0, 100, 100], "wires": wires, "vias": [], "pins": []}

    def test_two_vertical_straps_give_the_nearest_point_per_quadrant(self):
        g = self._geometry([["metal4", 29, 0, 31, 100], ["metal4", 69, 0, 71, 100], ["metal1", 0, 0, 100, 1]])
        self.assertEqual(em_core.quad_points(g), [[30, 25], [70, 25], [30, 75], [70, 75]])

    def test_one_strap_gives_two_points_after_removing_duplicates(self):
        g = self._geometry([["metal4", 49, 0, 51, 100]])
        self.assertEqual(em_core.quad_points(g), [[50, 25], [50, 75]])

    def test_horizontal_straps_clamp_along_the_wire(self):
        g = self._geometry([["metal7", 40, 9, 60, 11], ["metal7", 40, 89, 60, 91]])
        self.assertEqual(em_core.quad_points(g), [[40, 10], [60, 10], [40, 90], [60, 90]])

    def test_a_tie_goes_to_the_lowest_wire_index(self):
        g = self._geometry([["metal4", 19, 0, 21, 100], ["metal4", 29, 0, 31, 100]])
        self.assertEqual(em_core.quad_points(g)[0], [20, 25])

    def test_only_the_top_layer_counts_and_no_wires_is_an_error(self):
        g = self._geometry([["metal4", 29, 0, 31, 100], ["metal7", 0, 49, 100, 51]])
        self.assertEqual(em_core.quad_points(g), [[25, 50], [75, 50]])
        with self.assertRaises(ValueError):
            em_core.quad_points(self._geometry([]))

    def test_the_vsrc_file_has_x_y_size_and_voltage_per_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            geometry, out = os.path.join(tmp, "g.json"), os.path.join(tmp, "vsrc.loc")
            with open(geometry, "w") as f:
                json.dump(self._geometry([["metal4", 49, 0, 51, 100]]), f)
            extract_em_segments.write_vsrc(geometry, 1.1, out)
            with open(out) as f:
                self.assertEqual(f.read(), "50.0000,25.0000,1,1.1\n50.0000,75.0000,1,1.1\n")


class TestSourcesAndSummary(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _write(self, name, text):
        path = os.path.join(self.tmp.name, name)
        with open(path, "w") as f:
            f.write(text)
        return path

    def test_sources_are_counted_per_layer_and_converted_to_um(self):
        path = self._write("sources.txt", "V0 Node_metal7_480000_9800 0 DC 1.100000\nV1 Node_metal7_480000_19600 0 DC 1.100000\n"
                                          "V2 Node_metal4_34280_11200 0 DC 1.100000\n")
        out = em_core.parse_sources(path, 2000)
        self.assertEqual((out["total"], out["by_layer"]), (3, {"metal7": 2, "metal4": 1}))
        self.assertEqual(out["points_um"][0], ["metal7", 240.0, 4.9])
        self.assertEqual(out["points_um"][2], ["metal4", 17.14, 5.6])

    def test_absent_file_is_none_and_an_empty_file_is_zero_points(self):
        self.assertIsNone(em_core.parse_sources(os.path.join(self.tmp.name, "none.txt"), 2000))
        self.assertEqual(em_core.parse_sources(self._write("e.txt", ""), 2000), {"total": 0, "by_layer": {}, "points_um": []})

    def test_a_line_that_is_not_a_source_fails_loudly(self):
        with self.assertRaises(ValueError):
            em_core.parse_sources(self._write("bad.txt", "R0 a b R=1\n"), 2000)

    def test_ir_summary_reads_the_three_lines(self):
        path = self._write("ir.txt", "Worstcase voltage: 1.09e+00 V\nWorstcase IR drop: 1.12e-02 V\nPercentage drop  : 1.02 %\n"
                                     "Maximum current    : 1.93e-03 A\n")
        self.assertEqual(em_core.parse_ir_summary(path), {"worst_drop_v": 0.0112, "drop_pct": 1.02, "max_current_a": 0.00193})

    def test_ir_summary_is_none_when_the_file_or_a_line_is_missing(self):
        self.assertIsNone(em_core.parse_ir_summary(os.path.join(self.tmp.name, "none.txt")))
        self.assertIsNone(em_core.parse_ir_summary(self._write("short.txt", "Worstcase IR drop: 1.12e-02 V\n")))


SKY_LEF = os.path.join(FLOW_DIR, "platforms", "sky130hd", "lef", "sky130_fd_sc_hd.tlef")
NANGATE_LEF = os.path.join(FLOW_DIR, "platforms", "nangate45", "lef", "NangateOpenCellLibrary.tech.lef")
SKY_ORDER = {"li1": 0, "met1": 1, "met2": 2, "met3": 3, "met4": 4, "met5": 5}
SKY_THICKNESS = {"met1": 0.35, "met2": 0.35}
SKY_RAIL = ["met1", 0.0, 4.76, 10.0, 5.24]


def sky_via(x=5.0, y=5.0, n_cuts=4, cut_um=0.15):
    return {"name": "v", "x": x, "y": y, "n_cuts": n_cuts, "cut_area_um2": n_cuts * cut_um**2, "metals": ["met1", "met2"]}


def sky_design(wire_a=1e-4, via_a=1e-4, via=None):
    geo = geometry([SKY_RAIL], [via or sky_via()])
    rows = [row("met1", 1.0, 5.0, "met1", 2.0, 5.0, wire_a), row("met1", 5.0, 5.0, "met2", 5.0, 5.0, via_a)]
    built = em_core.build_segments(rows, geo, SKY_THICKNESS, order=SKY_ORDER)
    return dict(synthetic_design(), geometry=geo, segments=built["segments"], grid_rows=built["grid_rows"], total_current_a=1e-2,
                meta={"design": "sky130hd/gcd", "tag": "base", "net": "VDD", "tech_lef": "x.tlef", "supply_voltage": 1.8,
                      "stub_liberty": {"masters": ["fill_1", "tap_1"], "instances": 7}},
                limits=em_core.parse_current_limits(SKY_LEF), pin_layer="met1", via_resistance={"met1-met2": [4.5, 4.5]},
                via_resistance_source="the design database", setrc_match=True, layer_order=SKY_ORDER, library_temperature_c=25.0,
                conservation=[{"pair": "met1-met2", "sum_a": 1e-2, "ratio": 1.0}])


def usage_of(design, kind):
    return next(p for p in em_ranking.limit_usage(design)["per_layer"] if p["kind"] == kind)


class TestCurrentLimits(unittest.TestCase):
    def _lef(self, text):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = os.path.join(tmp.name, "t.lef")
        with open(path, "w") as f:
            f.write(text)
        return path

    def test_the_sky130hd_technology_file_parses_to_these_limits(self):
        self.assertEqual(em_core.parse_current_limits(SKY_LEF), {
            "wire_ma_per_um": {"met1": 2.8, "met2": 2.8, "met3": 6.8, "met4": 6.8, "met5": 10.17},
            "via_ma_per_cut": {"mcon": 0.36, "via": 0.29, "via2": 0.48, "via3": 0.48, "via4": 2.49},
            "cut_between": {("li1", "met1"): "mcon", ("met1", "met2"): "via", ("met2", "met3"): "via2", ("met3", "met4"): "via3",
                            ("met4", "met5"): "via4"},
            "cut_width_um": {"mcon": 0.17, "via": 0.15, "via2": 0.2, "via3": 0.2, "via4": 0.8},
            "temperature_c": 90.0,
        })

    def test_a_technology_file_without_limits_gives_an_empty_dict(self):
        self.assertEqual(em_core.parse_current_limits(NANGATE_LEF), {})

    def test_wrong_unit_comment_temperature_or_table_form_raises(self):
        block = "LAYER m1\n  TYPE ROUTING ;\n  {line}\nEND m1\n"
        good = "DCCURRENTDENSITY AVERAGE 2.8 ; # mA/um Iavg_max at Tj = 90oC"
        self.assertEqual(em_core.parse_current_limits(self._lef(block.format(line=good)))["wire_ma_per_um"], {"m1": 2.8})
        for line, words in ((good.replace("mA/um", "mA per via"), "mA/um"), (good.replace("at Tj = 90oC", ""), "Tj"),
                            ("DCCURRENTDENSITY AVERAGE 2.8 ;", "Tj"), ("DCCURRENTDENSITY AVERAGE", "not a single value")):
            with self.assertRaises(ValueError) as cm:
                em_core.parse_current_limits(self._lef(block.format(line=line)))
            self.assertIn(words, str(cm.exception))
        cut = "LAYER c\n  TYPE CUT ;\n  WIDTH 0.1 ;\n  DCCURRENTDENSITY AVERAGE 1 ; # mA/um at Tj = 90oC\nEND c\n"
        with self.assertRaises(ValueError):
            em_core.parse_current_limits(self._lef(cut))
        two = block.format(line=good) + block.format(line=good.replace("90oC", "110oC")).replace("m1", "m2")
        with self.assertRaises(ValueError) as cm:
            em_core.parse_current_limits(self._lef(two))
        self.assertIn("different temperatures", str(cm.exception))

    def test_a_met1_wire_at_its_limit_is_not_over_and_just_above_it_is(self):
        at = usage_of(sky_design(wire_a=1.344e-3), "wire")
        self.assertEqual((at["max_usage"], at["n_over"], at["n_near"], at["limit"], at["unit"]), (1.0, 0, 1, 2.8, "mA/um"))
        above = usage_of(sky_design(wire_a=1.3441e-3), "wire")
        self.assertEqual((above["n_over"], above["n_near"]), (1, 0))
        half = usage_of(sky_design(wire_a=0.672e-3), "wire")
        self.assertEqual((half["max_usage"], half["n_near"]), (0.5, 1))

    def test_a_via_limit_is_per_cut(self):
        via = usage_of(sky_design(via_a=1.16e-3), "via")
        self.assertEqual((via["layer"], via["max_usage"], via["n_over"], via["limit"], via["unit"]),
                         ("via", 1.0, 0, 0.29, "mA per cut"))

    def test_a_cut_of_another_size_is_undefined_and_not_scaled(self):
        lim = em_ranking.limit_usage(sky_design(via=sky_via(cut_um=0.2)))
        self.assertEqual([p["kind"] for p in lim["per_layer"]], ["wire"])
        self.assertEqual([u["id"] for u in lim["undefined"]], ["v0"])
        self.assertIn("not the minimum size", lim["undefined"][0]["reason"])

    def test_top_units_carry_their_place_in_the_current_density_ranking(self):
        top = em_ranking.limit_usage(sky_design(wire_a=1.344e-3))["top"]
        self.assertEqual([(u["id"], u["kind"], u["j_rank"]) for u in top], [("w0", "wire", 1), ("v0", "via", 1)])
        self.assertEqual((round(top[0]["width_um"], 6), top[1]["n_cuts"]), (0.48, 4))

    def test_without_limits_there_is_no_comparison_and_no_key(self):
        self.assertIsNone(em_ranking.limit_usage(dict(sky_design(), limits={})))
        for design in (synthetic_design(), dict(synthetic_design(), limits={})):
            result = em_ranking.rank(design, np.zeros((64, 64)))
            self.assertNotIn("limits", result)
            self.assertNotIn("Comparison with the technology", em_ranking.build_html(result))
        real = em_core.load_design(GCD_DIR, FLOW_DIR)
        self.assertEqual((real["limits"], real["pin_layer"]), ({}, "metal1"))
        self.assertNotIn("offset_rows", real["via_match"])
        self.assertNotIn("limits", em_ranking.rank(real, np.zeros((64, 64))))

    def test_the_page_says_nothing_about_nangate45_or_pin_rows_it_does_not_have(self):
        design = sky_design()
        design["meta"] = dict(design["meta"], design="sky130hd/ibex")
        result = em_ranking.rank(design, np.zeros((64, 64)))
        json.dumps({k: v for k, v in result.items() if not k.startswith("_")}, allow_nan=False)
        text = em_ranking.build_html(result)
        for words in ("metal1", "reviewer", "111%", "nangate", "Pin connection</dt>", "lowest metal layer", "not against a limit",
                      "No allowed-current limits", "short links inside cell", "of rows"):
            self.assertNotIn(words, text)
        for words in ("Comparison with the technology", "No grid wire or via listed in em.rpt exceeds its limit",
                      "does not show the design is safe", "not signoff and gives no lifetime", "edge cuts carry more",
                      "li1 has no limit", "does not list the links from the grid to the cells",
                      "Cells with no power data were given zero power for the circuit export", "7 instances of fill_1, tap_1",
                      "checked during development (byte comparison with a plain run", "not by this run",
                      "No setRC file was sourced", "equal those in the platform", "Per cut, from the design database: met1-met2 4.5 ohm",
                      "look low to us and were not verified"):
            self.assertIn(words, text)
        checks = {c["id"]: c for c in result["checks"]}
        self.assertEqual((checks["A1b"]["passed"], em_ranking._status(checks["A1b"])), (None, "not computed"))

    def test_an_exceeded_limit_is_counted_and_the_nothing_over_sentence_is_gone(self):
        result = em_ranking.rank(sky_design(wire_a=2e-3), np.zeros((64, 64)))
        verdict = em_ranking.limit_headline(result)
        self.assertIn("1 of 2 compared grid wires and vias exceed their limit", verdict)
        self.assertNotIn("No grid wire or via", verdict)

    def test_ground_total_note_uses_the_platform_voltage(self):
        self.assertIn("power / 1.8 V", em_ranking._ground_total_note({"design": {"net_type": "ground"}, "_supply_voltage": 1.8}))


class TestOffsetViaRows(unittest.TestCase):
    OFFSET = row("met1", 5.0, 2.0, "met2", 3.0, 5.0, 1e-5)

    def _build(self, rows, vias, order=SKY_ORDER):
        return em_core.build_segments(rows, geometry(vias=vias), SKY_THICKNESS, order=order)

    def test_a_row_moved_off_its_via_matches_at_lower_x_and_upper_y(self):
        for r in (self.OFFSET, row("met2", 3.0, 5.0, "met1", 5.0, 2.0, 1e-5)):
            out = self._build([r], [sky_via()])
            self.assertEqual(([s["unit"] for s in out["segments"]], out["offset_via_rows"], out["unmatched"]), (["v0"], 1, []))
        self.assertEqual(len(self._build([self.OFFSET], [sky_via()], order=None)["unmatched"]), 1)
        swapped = row("met1", 3.0, 5.0, "met2", 5.0, 2.0, 1e-5)
        self.assertEqual(len(self._build([swapped], [sky_via()])["unmatched"]), 1)

    def test_the_offset_rule_uses_the_same_tolerance(self):
        inside = self._build([self.OFFSET], [sky_via(x=5.29)])
        self.assertEqual(inside["offset_via_rows"], 1)
        outside = self._build([self.OFFSET], [sky_via(x=5.31)])
        self.assertEqual((outside["offset_via_rows"], len(outside["unmatched"])), (0, 1))

    def test_a_normal_match_is_never_overridden(self):
        out = self._build([self.OFFSET], [sky_via(), sky_via(x=3.0)])
        self.assertEqual(([s["unit"] for s in out["segments"]], out["offset_via_rows"]), (["v1"], 0))
        normal = row("met1", 5.0, 5.0, "met2", 5.0, 5.0, 3e-5)
        out = self._build([self.OFFSET, normal], [sky_via()])
        self.assertEqual([s["current_a"] for s in out["segments"]], [3e-5])
        self.assertEqual((len(out["duplicate_via_rows"]), out["offset_via_rows"]), (1, 0))


class TestSkyLayerOrder(unittest.TestCase):
    def test_the_order_comes_from_the_technology_file(self):
        self.assertEqual(em_core.layer_order(SKY_LEF), SKY_ORDER)

    def test_li1_is_below_met1_when_judging_a_layer_pair(self):
        rows = [row("li1", 1.0, 1.0, "met1", 1.0, 1.0, 1e-3)]

        def applicable(sources, loads):
            out = em_core.signed_conservation(rows, {}, 1e-3, 1e-12, "power", "draw", sources, loads, SKY_ORDER)
            return out[0]["applicable"]

        self.assertTrue(applicable(["met5"], ["li1"]))
        self.assertTrue(applicable(["met1"], ["li1"]))
        self.assertFalse(applicable(["met5"], ["met1"]))

    def test_load_design_uses_the_pin_layer_order_limits_and_via_resistance(self):
        with tempfile.TemporaryDirectory() as tmp:
            def write(name, text):
                with open(os.path.join(tmp, name), "w") as f:
                    f.write(text)

            write("em.rpt", "Node0 Layer,Node0 X location,Node0 Y location,Node1 Layer,Node1 X location,Node1 Y location,Current\n"
                  "met1,5.0,2.0,met2,3.0,5.0,1e-3\nli1,1.0,1.0,met1,1.0,1.0,1e-3\n")
            write("ir_report.txt", "Total power      : 1.80e-03 W\nSupply voltage   : 1.80e+00 V\n")
            write("meta.json", json.dumps({"design": "sky130hd/t", "tag": "base", "net": "VDD", "tech_lef": SKY_LEF, "dbu": 1000,
                                           "pin_layer": "met1"}))
            write("geometry.json", json.dumps(geometry(vias=[sky_via()])))
            write("via_flow.csv", "layer0,x0,y0,layer1,x1,y1,down_a,r_ohm\nmet1,5.0000,2.0000,met2,3.0000,5.0000,1e-3,1.125\n"
                  "li1,1.0000,1.0000,met1,1.0000,1.0000,1e-3,0.001\n")
            write("solve.json", json.dumps({"load_polarity": "draw", "source_layers": ["met5"], "load_layers": ["met1"],
                                            "load_sum_a": 1e-3}))
            design = em_core.load_design(tmp, ".")
        self.assertEqual((design["pin_layer"], design["via_match"]["offset_rows"]), ("met1", 1))
        self.assertEqual(design["via_resistance"], {"met1-met2": [4.5, 4.5]})
        self.assertEqual(design["limits"]["temperature_c"], 90.0)
        self.assertEqual({p["pair"]: p["applicable"] for p in design["signed_conservation"]},
                         {"li1-met1": False, "met1-met2": True})


class TestSkyExtraction(unittest.TestCase):
    setUp = TestExtractErrors.setUp
    STUB = {"masters": ["fill_1"], "instances": 3}
    CUTS = {"via": 4.5}
    SIGNS = {"positive": 90, "negative": 2, "zero": 0}
    NEGATIVE = "ValueError: the netlist's loads are absent, all zero or of both signs, so their polarity is not defined"

    def _run(self, platform, ir_text="", written=extract_em_segments.SOLVE_FILES, solve_log="", returncode=0):
        results = os.path.join(self.tmp.name, "results", platform, "gcd", "base")
        os.makedirs(results, exist_ok=True)
        for name in ("6_final.odb", "6_final.sdc"):
            open(os.path.join(results, name), "w").close()

        def fake_run(cmd, **kwargs):
            self.script = cmd[-1]
            for name in ("em.rpt", "geometry.json", *written):
                open(os.path.join(self.out, name), "w").close()
            stub = json.dumps(dict(self.STUB, cut_resistance_ohm=self.CUTS))
            for name, text in (("ir_report.txt", ir_text), ("solve.log", solve_log), ("stub.json", stub),
                               ("load_signs.json", json.dumps(self.SIGNS))):
                with open(os.path.join(self.out, name), "w") as f:
                    f.write(text)
            return subprocess.CompletedProcess(cmd, returncode, "", "")

        with mock.patch.object(extract_em_segments.subprocess, "run", side_effect=fake_run):
            extract_em_segments.run_design(f"{platform}/gcd", "base", "VDD", self.out)

    def _read(self, name):
        with open(os.path.join(self.out, name)) as f:
            return f.read()

    def _meta(self):
        return json.loads(self._read("meta.json"))

    def test_one_run_reads_the_stub_after_the_platform_library(self):
        self._run("sky130hd")
        tcl = self._read("run.tcl")
        self.assertIn("read_liberty /plat/lib/sky130_fd_sc_hd__tt_025C_1v80.lib\nread_liberty /out/stub.lib\nread_db", tcl)
        self.assertLess(tcl.index("analyze_power_grid"), tcl.index("catch {write_pg_spice -net VDD /tmp/pg.sp}"))
        self.assertEqual(tcl.count("analyze_power_grid"), 1)
        for words in ("dbInst_destroy", "setRC"):
            self.assertNotIn(words, tcl)
        self.assertLess(self.script.index("--stub"), self.script.index("/out/run.tcl"))
        meta = self._meta()
        self.assertEqual((meta["pin_layer"], meta["stub_liberty"], meta["solve"], meta["voltage"], meta["dbu"]),
                         ("met1", self.STUB, "pg_spice", 1.8, 1000))
        self.assertEqual(meta["cut_resistance_ohm"], self.CUTS)
        for key in ("solve_failure", "load_signs"):
            self.assertNotIn(key, meta)
        self.assertLess(self.script.index("--load-signs"), self.script.index("/code/em_solve.py"))

    def test_a_failed_solve_finishes_records_why_and_keeps_no_circuit_files(self):
        self._run("sky130hd", written=("sources.txt", "via_flow.csv"), solve_log="Traceback\n" + self.NEGATIVE + "\n")
        meta = self._meta()
        self.assertIsNone(meta["solve"])
        self.assertIn(self.NEGATIVE, meta["solve_failure"])
        self.assertIn("solve.json", meta["solve_failure"])
        self.assertEqual(meta["load_signs"], self.SIGNS)
        for name in extract_em_segments.SOLVE_FILES:
            self.assertFalse(os.path.exists(os.path.join(self.out, name)), name)

    def test_a_failed_export_is_recorded_even_if_files_are_there(self):
        self._run("sky130hd", ir_text="[em] circuit export failed: map::at\n")
        self.assertEqual(self._meta()["solve_failure"], "PDNSim's circuit export (write_pg_spice) failed: map::at")
        self.assertFalse(os.path.exists(os.path.join(self.out, "sources.txt")))

    def test_a_failed_openroad_run_is_still_fatal(self):
        with self.assertRaises(SystemExit):
            self._run("sky130hd", returncode=1)
        self.assertFalse(os.path.exists(os.path.join(self.out, "meta.json")))

    def test_nangate45_keeps_its_script_meta_keys_and_fatal_solve_failure(self):
        self._run("nangate45")
        with open(os.path.join(GCD_DIR, "run.tcl")) as f:
            self.assertEqual(self._read("run.tcl"), f.read())
        for words in ("--stub", "--load-signs", "true;", "circuit export failed"):
            self.assertNotIn(words, self.script)
        self.assertTrue(self.script.endswith("> /out/ir_report.txt 2>&1 && grep '^V' /tmp/pg.sp > /out/sources.txt && python3 "
                                             "/code/em_solve.py --netlist /tmp/pg.sp --dbu 2000 --out-dir /out > /out/solve.log 2>&1"))
        with open(os.path.join(GCD_DIR, "meta.json")) as f:
            self.assertEqual(set(self._meta()), set(json.load(f)))
        os.remove(os.path.join(self.out, "meta.json"))
        for written, returncode in ((("sources.txt",), 0), (extract_em_segments.SOLVE_FILES, 1)):
            with self.assertRaises(SystemExit) as cm:
                self._run("nangate45", written=written, solve_log=self.NEGATIVE, returncode=returncode)
            self.assertIn("Extraction failed", str(cm.exception))
            self.assertFalse(os.path.exists(os.path.join(self.out, "meta.json")))


PG_LIB = """library ("platform") {
    voltage_unit : "1V";
    voltage_map("VPWR", 1.8);
    cell ("known_1") {
        pg_pin ("VGND") {
            pg_type : "primary_ground";
            voltage_name : "VGND";
        }
        pg_pin ("VPWR") {
            pg_type : "primary_power";
            related_bias_pin : "VNB";
            voltage_name : "VPWR";
        }
    }
}
"""


class TestStubLiberty(unittest.TestCase):
    MASTERS = {"tap_1": [("VPWR", "POWER", "INOUT"), ("VGND", "GROUND", "INOUT"), ("A", "SIGNAL", "INPUT")]}

    def test_header_pins_and_zero_leakage_come_out(self):
        text = extract_em_segments.stub_liberty(PG_LIB, self.MASTERS)
        self.assertTrue(text.startswith('library ("em_zero_power_stub") {\n    voltage_unit : "1V";'))
        for words in ('cell ("tap_1")', "cell_leakage_power : 0.0;", 'pg_type : "primary_power";', 'pg_pin ("VGND")',
                      'pin ("A") { direction : "input"; }'):
            self.assertIn(words, text)
        for words in ("known_1", "related_bias_pin", "internal_power", "leakage_power ()"):
            self.assertNotIn(words, text)
        self.assertEqual(text.count("{"), text.count("}"))

    def test_a_power_pin_the_platform_library_does_not_describe_raises(self):
        with self.assertRaises(ValueError):
            extract_em_segments.stub_liberty(PG_LIB, {"m": [("VDDX", "POWER", "INOUT")]})

    def test_no_missing_cells_gives_a_library_without_cells(self):
        self.assertNotIn("cell (", extract_em_segments.stub_liberty(PG_LIB, {}))

    def test_only_cells_without_a_liberty_entry_are_stubbed_and_their_instances_counted(self):
        def master(name):
            term = mock.Mock(**{"getName.return_value": "VPWR", "getSigType.return_value": "POWER",
                                "getIoType.return_value": "INOUT"})
            return mock.Mock(**{"getName.return_value": name, "getMTerms.return_value": [term]})

        insts = [mock.Mock(**{"getMaster.return_value": master(n)}) for n in ("tap_1", "known_1", "tap_1")]
        odb = mock.MagicMock()
        odb.dbDatabase.create.return_value.getChip.return_value.getBlock.return_value.getInsts.return_value = insts
        layers = [mock.Mock(**{"getName.return_value": name, "getType.return_value": kind, "getResistance.return_value": ohm})
                  for name, kind, ohm in (("met1", "ROUTING", 0.125), ("via", "CUT", 4.5))]
        odb.dbDatabase.create.return_value.getTech.return_value.getLayers.return_value = layers
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, {"odb": odb}):
            lib, out, summary = (os.path.join(tmp, name) for name in ("p.lib", "stub.lib", "stub.json"))
            with open(lib, "w") as f:
                f.write(PG_LIB)
            extract_em_segments.write_stub("x.odb", lib, out, summary)
            with open(out) as f:
                text = f.read()
            self.assertEqual(em_core.read_json(summary), {"masters": ["tap_1"], "instances": 2, "cut_resistance_ohm": {"via": 4.5}})
        self.assertEqual(extract_em_segments.LIBERTY_CELL.findall(text), ["tap_1"])


class TestNoSolve(unittest.TestCase):
    REASON = "the circuit solve wrote no solve.json: ValueError: loads of both signs"
    SIGNS = {"positive": 90, "negative": 2, "zero": 0}

    def _result(self, signs=SIGNS, name="sky130hd/gcd", ratio=1.0):
        design = sky_design()
        design["meta"] = dict(design["meta"], design=name, solve_failure=self.REASON, load_signs=signs)
        # even with a solve that would pass, a recorded failure must win
        design.update(signed_conservation=[_pair("met1-met2")], solve_meta=_solve(1e-2, sources=("met5",), loads=("li1",)),
                      solve_agreement={"worst_rel": 0.0, "n_unmatched": 0, "floor_a": 1e-7}, via_resistance=None,
                      conservation=[{"pair": "met1-met2", "sum_a": ratio * 1e-2, "ratio": ratio}])
        return em_ranking.rank(design, np.zeros((64, 64)))

    def _a2(self, result):
        return {c["id"]: c for c in result["checks"]}["A2"]

    def test_a2_is_not_computed_in_plain_words_and_nothing_reads_it_as_a_pass(self):
        result = self._result()
        checks = {c["id"]: c for c in result["checks"]}
        a2 = checks["A2"]
        self.assertEqual((a2["passed"], a2["status"], em_ranking._status(a2)), (None, "not computed", "not computed"))
        self.assertTrue(a2["detail"].startswith(
            "Not computed: the circuit has a few loads with negative current as well as positive, so the solve that gives current "
            "directions refuses it (the guard is unchanged). 2 of 92 loads are negative."))
        self.assertIn("For information only: via currents added without sign equal the supply current (0.01 A) for each layer pair. "
                      "This is what balance would give if no via carried current backwards, but without directions that is not shown.",
                      a2["detail"])
        for words in ("ValueError", "pass", "antenna"):
            self.assertNotIn(words, a2["detail"])
        self.assertEqual(checks["A2u"]["status"], "info")
        self.assertNotIn("excess", checks["A2u"]["detail"])
        self.assertEqual(em_compare._check_status(a2), "not computed")
        self.assertEqual(em_overview.check_status(a2), "not computed")
        text = em_ranking.build_html(result)
        section = text[text.index("Comparison with the technology"):]
        self.assertIn("<strong>The balance check was not run for this design</strong>", section)
        for words in ("ValueError", "A2 reports the tool", "was not computed: Not computed"):
            self.assertNotIn(words, text)
        self.assertIn("Per-cut via resistances are not available in this folder.", text)

    def test_the_reviewer_findings_appear_only_on_the_designs_they_were_made_on(self):
        self.assertIn("antenna-diode cells", self._a2(self._result(name="sky130hd/aes"))["detail"])
        for name, rerun, antenna in (("sky130hd/aes", True, True), ("sky130hd/gcd", True, False), ("sky130hd/ibex", False, False)):
            text = em_ranking.build_html(self._result(name=name))
            self.assertEqual(("59.4% to 56.9% on gcd" in text, "antenna-diode" in text), (rerun, antenna), name)

    def test_other_failures_and_unequal_sums_are_not_described_as_the_known_case(self):
        detail = self._a2(self._result(signs=None, ratio=1.2))["detail"]
        self.assertIn("failed for this run; the reason is recorded in meta.json", detail)
        self.assertIn("added without sign, over the supply current: met1-met2 1.2000.", detail)
        self.assertNotIn("negative current", detail)

    def test_compare_does_not_ask_to_re_extract_a_recorded_failure(self):
        checks = self._result()["checks"]
        with tempfile.TemporaryDirectory() as tmp:
            recorded = em_compare._a2_remedy(tmp, checks, {"solve_failure": self.REASON})
            self.assertEqual(recorded, "extraction recorded why there is no circuit solve; see meta.json")
            self.assertIn("re-run extraction", em_compare._a2_remedy(tmp, checks, {}))

    def test_a_run_with_a_solve_has_no_balance_warning(self):
        design = sky_design()
        design.update(signed_conservation=[_pair("met1-met2")], solve_meta=_solve(1e-2, sources=("met5",), loads=("li1",)),
                      solve_agreement={"worst_rel": 0.0, "n_unmatched": 0, "floor_a": 1e-7})
        result = em_ranking.rank(design, np.zeros((64, 64)))
        self.assertTrue(self._a2(result)["passed"])
        self.assertNotIn("balance check was not run", em_ranking.build_html(result))

    def test_the_supply_sentence_claims_no_counted_points_without_sources(self):
        pins = {"pins": [{"name": "VDD", "n_shapes": 2, "n_top_shapes": 2}], "n_top_wires": 2, "n_top_wires_overlapped": 2}
        for dead, name in ((True, "met5"), (False, "met5")):
            result = _result(grid_rows={name: {"total": 3, "nonzero": 0 if dead else 3}}, supply_pins=pins, name="sky130hd/gcd")
            result["_pin_layer"] = "met1"
            result["assumptions"]["top_layer"] = name
            text = em_ranking.supply_sentence(result)
            self.assertNotIn("were supply points", text)
            self.assertNotIn("counted from", text)
            self.assertNotIn("has no shapes", text)
        self.assertIn("not identified from the files", text)


def supplied_from_the_top(**kwargs):
    """A sky design whose met5 strap is covered by the net's pin and carries no current."""
    design = sky_design(**kwargs)
    strap = ["met5", 0.0, 15.0, 10.0, 16.6]
    design["geometry"] = dict(design["geometry"], wires=design["geometry"]["wires"] + [strap],
                              pins=[{"name": "VDD", "shapes": [strap]}])
    design["grid_rows"] = dict(design["grid_rows"], met5={"total": 4, "nonzero": 0})
    return design


class TestLimitConditions(unittest.TestCase):
    def _result(self, **kwargs):
        return em_ranking.rank(supplied_from_the_top(**kwargs), np.zeros((64, 64)))

    def test_a_hotter_limit_is_lower(self):
        for ea in em_ranking.EA_LIST:
            for n in em_ranking.N_LIST:
                self.assertEqual(em_ranking._derate_factor(90, 90, ea, n), 1)
                self.assertLess(em_ranking._derate_factor(105, 90, ea, n), 1)
                self.assertLess(em_ranking._derate_factor(125, 90, ea, n), em_ranking._derate_factor(105, 90, ea, n))
        self.assertAlmostEqual(em_ranking._derate_factor(105, 90, 0.7, 2), 0.6417, places=3)
        self.assertAlmostEqual(em_ranking._derate_factor(105, 90, 1.1, 1), 0.2481, places=3)

    def test_the_derated_range_and_the_number_of_combinations_over(self):
        at_105, at_125 = em_ranking.limit_usage(supplied_from_the_top(wire_a=0.5 * 1.344e-3))["derated"]
        self.assertEqual((at_105["t_c"], at_105["n_combinations"], at_125["t_c"]), (105, 6, 125))
        self.assertAlmostEqual(at_105["lowest"], 0.5 / 0.6417, places=3)
        self.assertAlmostEqual(at_105["highest"], 0.5 / 0.2481, places=2)
        self.assertEqual(at_105["n_over"], sum(0.5 / em_ranking._derate_factor(105, 90, ea, n) > 1
                                               for ea in em_ranking.EA_LIST for n in em_ranking.N_LIST))
        self.assertTrue(0 < at_105["n_over"] < 6)

    def test_the_per_array_reading_does_not_multiply_by_the_cuts(self):
        array = em_ranking.limit_usage(supplied_from_the_top(via_a=0.58e-3))["per_array"]
        self.assertEqual((array["n_over"], array["max_usage"], array["worst_id"]), (1, 2.0, "v0"))
        self.assertEqual(em_ranking.limit_usage(supplied_from_the_top(via_a=0.29e-3))["per_array"]["n_over"], 0)

    def test_layers_with_nothing_compared_are_listed_with_the_reason(self):
        lim = em_ranking.limit_usage(supplied_from_the_top())
        found = {(n["kind"], n["layer"]): n["reason"] for n in lim["not_compared"]}
        self.assertEqual(found[("wire", "met5")], "no current along it, because every node on it is a supply point")
        self.assertEqual(found[("wire", "li1")], "the technology file gives no limit for it")
        self.assertIn(("via", "mcon"), found)
        self.assertNotIn(("wire", "met1"), found)
        text = em_ranking.build_html(self._result())
        for words in ("<td>met5</td><td>wire</td><td colspan='6'>not compared: no current along it",
                      "<td>li1</td><td>wire</td><td colspan='6'>not compared"):
            self.assertIn(words, text)

    def test_the_conditions_sit_with_the_headline(self):
        result = self._result(wire_a=0.5 * 1.344e-3, via_a=0.58e-3)
        headline = em_ranking.limit_headline(result)
        self.assertTrue(headline.startswith("Under PDNSim's supply model, reading via limits per cut, at the limit temperature of "
                                            "90 °C, the largest usage is 50% ("))
        temperature, array, supply, activity = em_ranking.limit_conditions(result)
        for words in ("Tj = 90 °C", "no derating is applied", "library at 25 °C", "assumes 105 °C and above",
                      "ESTIMATE, not part of the technology file", "at 105 °C", "at 125 °C", "of 6 combinations"):
            self.assertIn(words, temperature)
        for words in ("'mA per via'", "1 via would be over the limit", "200% (v0)"):
            self.assertIn(words, array)
        self.assertIn("met5 is not compared, and neither is how current reaches it", supply)
        self.assertIn("rise 2 times", activity)
        text = em_ranking.build_html(result)
        card = text[text.index("<div class='card'><p>Under PDNSim"):]
        card = card[:card.index("</div>")]
        self.assertIn("This changes if:", card)
        self.assertEqual(card.count("<li>"), 4)

    def test_a_via_matched_by_the_offset_rule_is_marked_and_named_when_it_is_the_worst(self):
        design = sky_design(via_a=1e-3)
        offset = row("met1", 5.0, 2.0, "met2", 3.0, 5.0, 1e-3)
        built = em_core.build_segments([offset], design["geometry"], SKY_THICKNESS, order=SKY_ORDER)
        design["segments"] = built["segments"]
        result = em_ranking.rank(design, np.zeros((64, 64)))
        self.assertTrue(result["limits"]["top"][0]["offset_match"])
        self.assertIn("This via was matched by the offset rule", em_ranking.limit_headline(result))
        self.assertIn("<td>yes</td></tr>", em_ranking.build_html(result))
        normal = em_ranking.rank(sky_design(via_a=1e-3), np.zeros((64, 64)))
        self.assertFalse(normal["limits"]["top"][0]["offset_match"])
        self.assertNotIn("offset rule", em_ranking.limit_headline(normal))

    def test_cut_layers_are_looked_up_in_the_technology_file_order_not_by_name(self):
        design = sky_design()
        design["geometry"]["vias"][0]["metals"] = ["alpha", "zeta"]
        design["layer_order"] = {"zeta": 0, "alpha": 1}
        limits = dict(design["limits"], cut_between={("zeta", "alpha"): "via"})
        via = next(s for s in design["segments"] if s["kind"] == "via")
        self.assertEqual(em_ranking._piece_usage(design, limits, via)[0], "via")

    def test_library_temperature_and_setrc_values_are_read_from_the_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "f")
            for text, expected in (("read_liberty /plat/lib/x__tt_025C_1v80.lib\n", 25.0),
                                   ("read_liberty /plat/lib/x__ff_n40C_1v95.lib\n", -40.0), ("read_liberty /plat/typical.lib\n", None)):
                with open(path, "w") as f:
                    f.write(text)
                self.assertEqual(em_core.library_temperature_c(path), expected)
            with open(path, "w") as f:
                f.write("set_layer_rc -layer met1 -resistance 1\nset_layer_rc -via via -resistance 4.5E-3\n")
            self.assertTrue(em_core.setrc_matches(path, {"via": 4.5, "mcon": 9.0}))
            self.assertFalse(em_core.setrc_matches(path, {"via": 4.6}))
            self.assertIsNone(em_core.setrc_matches(path + "x", {"via": 4.5}))
        self.assertEqual(em_core.database_via_resistance({"via": 4.5}, [sky_via()], {("met1", "met2"): "via"}, SKY_ORDER),
                         {"met1-met2": [4.5, 4.5]})


class TestLoadSigns(unittest.TestCase):
    def test_loads_are_counted_by_sign(self):
        with tempfile.TemporaryDirectory() as tmp:
            netlist, out = os.path.join(tmp, "pg.sp"), os.path.join(tmp, "s.json")
            with open(netlist, "w") as f:
                f.write("I0 a 0 DC 1e-3\nI1 b 0 DC -1e-9\nI2 c 0 DC 0\n")
            extract_em_segments.write_load_signs(netlist, out)
            self.assertEqual(em_core.read_json(out), {"positive": 1, "negative": 1, "zero": 1})


@unittest.skipUnless(os.path.isdir(GCD_DIR), "gcd EM data not present")
class TestRealGcd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design = em_core.load_design(GCD_DIR, FLOW_DIR)

    def test_every_via_row_matched_including_the_offset_one(self):
        vias = [s for s in self.design["segments"] if s["kind"] == "via"]
        self.assertEqual(len(vias), 36)
        self.assertEqual(len({s["unit"] for s in vias}), 36)
        self.assertEqual(self.design["via_match"]["duplicate_rows"], 0)
        self.assertEqual(self.design["unmatched"], [])

    def test_conservation(self):
        for c in self.design["conservation"]:
            self.assertGreater(c["ratio"], 0.99)
            self.assertLess(c["ratio"], 1.01)

    def test_hand_calculations(self):
        via = next(s for s in self.design["segments"] if s["kind"] == "via" and s["x"] == 17.14 and s["y"] == 11.2 and s["layer"] == "metal1-metal2")
        self.assertAlmostEqual(via["current_a"], 3.579e-4)
        self.assertAlmostEqual(via["j_ma_cm2"], 3.579e-4 / 0.0147 * 100, delta=1e-9 * 2.4347)
        wire = next(
            s for s in self.design["segments"]
            if s["kind"] == "wire" and s["y"] == 11.2 and abs(s["x0"] - 16.97) < 1e-9 and abs(s["x1"] - 17.04) < 1e-9
        )
        self.assertAlmostEqual(wire["area_um2"], 0.17 * 0.13, delta=1e-9)
        self.assertAlmostEqual(wire["j_ma_cm2"], 2.870e-4 / 0.0221 * 100, delta=1e-9 * 1.2986)

    def test_ranking_runs_and_flags_are_present(self):
        pattern = np.random.default_rng(0).random((64, 64))
        result = em_ranking.rank(self.design, pattern)
        self.assertEqual(len(result["scenarios"]), 25)
        self.assertEqual(sum(u["kind"] == "via" for u in result["units"]), 36)
        self.assertNotIn("balance", result)
        self.assertIn("<html", em_ranking.build_html(result))


if __name__ == "__main__":
    unittest.main()
