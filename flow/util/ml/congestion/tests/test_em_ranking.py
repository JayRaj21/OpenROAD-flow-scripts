import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.dont_write_bytecode = True
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "reliability"))

import em_core  # noqa: E402
import em_ranking  # noqa: E402
import extract_em_segments  # noqa: E402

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
        a2 = {c["id"]: c for c in result["checks"]}["A2"]["detail"]
        self.assertIn("A2 uses the total power from power_report.txt (9 digits after the decimal point)", a2)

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


def _result(grid_rows=None, die=(0, 0, 36.7, 36.7), bump=None, pin_a=1e-6, wire_a=1e-5, name="nangate45/gcd", net="VDD",
            net_type="power", scale=1.0, command=None, supply_pins=None):
    unit = {"id": "w0", "kind": "wire", "layer": "metal1", "rank": 1, "x": 1.0, "y": 2.0, "j_ma_cm2": 0.1, "current_a": 1e-5,
            "share": 0.05}
    scen = {"dt_c": 5, "ea_ev": 0.7, "n": 1, "classes": {"wire": {"changed": False}}}
    return {
        "units": [unit], "classes": ["wire"], "grid_rows": grid_rows or {"metal4": {"total": 11, "nonzero": 11}}, "scenarios": [scen],
        "pin_stats": {"count": 2, "max_a": pin_a, "sum_a": 2e-6, "max_pin_layer_a": pin_a}, "pin_count_share": 0.1,
        "max_wire_pin_layer_a": wire_a,
        "checks": [], "design": {"die_um": list(die), "n_nonzero_rows": 100, "n_unmatched_rows": 0, "name": name, "net": net,
                   "net_type": net_type, "activity_scale": scale, "activity_command": command,
                   "power_source": {"file": "power_report.txt", "digits": 9}},
        "via_match": {"matched_current_share": 1.0, "duplicate_rows": 0}, "conservation": [{"pair": "a-b", "ratio": 1.0}],
        "pin_current_share": 0.5,
        "assumptions": {"bump": bump, "label_flat": False, "top_layer": "metal4", "zero_current_a": 3e-12, "hotspot_grid": 8,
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
        self.assertEqual(checks["A2"]["title"], "Via currents add up to the supply current")
        self.assertIn("(sum of via current / supply current; need 1 +/- 0.01). Load current passes downward through each via level", checks["A2"]["detail"])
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
        self.assertEqual(checks["A2"]["title"], "Via currents add up to the ground return current")
        self.assertIn("(VDD's total current, power / 1.1 V)", checks["A2"]["detail"])
        self.assertIn("Return current passes upward through each via level", checks["A2"]["detail"])
        self.assertNotIn("supply current", checks["A2"]["detail"])
        for key in ("A1b", "A5"):
            self.assertIn("not checked for nangate45/gcd VSS", checks[key]["detail"])
        self.assertEqual(checks["A5"]["status"], "info")
        self.assertIn("111% on gcd, 99.9% on ibex", checks["A1b"]["detail"])

    def test_other_design_vdd_also_gets_the_scope_sentence(self):
        r = _result(name="nangate45/swerv")
        self.assertIn("not checked for nangate45/swerv VDD", {c["id"]: c for c in em_ranking.build_checks(r)}["A5"]["detail"])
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

    def test_dependence_sentence_is_scoped_to_the_ibex_vdd_check(self):
        ibex = em_ranking.supply_dependence_sentence(_result(name="nangate45/ibex"))
        self.assertIn("Which pieces rank worst depends on this supply model.", ibex)
        self.assertIn("one-off check on ibex VDD with its pin removed, PDNSim fell back to a bump pattern and the worst IR drop rose from 1.0% to 18.9% "
                      "(reviewer's check; the tool does not repeat it)", ibex)
        for r, label in ((_result(name="nangate45/swerv"), "nangate45/swerv VDD"), (_result(name="nangate45/ibex", net="VSS", net_type="ground"), "nangate45/ibex VSS"),
                         (_result(name="nangate45/ibex", scale=0.5), "nangate45/ibex VDD at 0.5x activity")):
            text = em_ranking.supply_dependence_sentence(r)
            self.assertIn(f"not checked for {label}", text)
            self.assertNotIn("18.9%", text)

    def test_limits_list_carries_the_dependence_sentence(self):
        text = em_ranking.build_html(em_ranking.rank(synthetic_design(), np.zeros((64, 64))))
        self.assertIn("Which pieces rank worst depends on this supply model.", text)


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
        self.assertIn("this tool does not repeat it", c["detail"])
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
        self.assertIn("does not test the supply model", c["detail"])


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

    def _failing_run(self, net="VSS", scale=1.0):
        def fake_run(cmd, **kwargs):
            with open(os.path.join(self.out, "ir_report.txt"), "w") as f:
                f.write("a\n[ERROR] net NOPE not found\n")
            return subprocess.CompletedProcess(cmd, 1, "", "")

        with mock.patch.object(extract_em_segments.subprocess, "run", side_effect=fake_run):
            with self.assertRaises(SystemExit) as cm:
                extract_em_segments.run_design("nangate45/gcd", "base", net, self.out, scale)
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
            for name in ("em.rpt", "ir_report.txt", "geometry.json"):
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
