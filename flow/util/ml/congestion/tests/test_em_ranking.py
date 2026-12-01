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
    return {"die": [0, 0, 20, 20], "wires": [list(w) for w in wires], "vias": list(vias)}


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


def _result(grid_rows=None, die=(0, 0, 36.7, 36.7), bump=None, pin_a=1e-6, wire_a=1e-5):
    unit = {"id": "w0", "kind": "wire", "layer": "metal1", "rank": 1, "x": 1.0, "y": 2.0, "j_ma_cm2": 0.1, "current_a": 1e-5,
            "share": 0.05}
    scen = {"dt_c": 5, "ea_ev": 0.7, "n": 1, "classes": {"wire": {"changed": False}}}
    return {
        "units": [unit], "classes": ["wire"], "grid_rows": grid_rows or {"metal4": {"total": 11, "nonzero": 11}}, "scenarios": [scen],
        "pin_stats": {"count": 2, "max_a": pin_a, "sum_a": 2e-6, "max_pin_layer_a": pin_a}, "pin_count_share": 0.1,
        "max_wire_pin_layer_a": wire_a,
        "checks": [], "design": {"die_um": list(die), "n_nonzero_rows": 100, "n_unmatched_rows": 0},
        "via_match": {"matched_current_share": 1.0, "duplicate_rows": 0}, "conservation": [{"pair": "a-b", "ratio": 1.0}],
        "pin_current_share": 0.5,
        "assumptions": {"bump": bump, "label_flat": False, "top_layer": "metal4", "zero_current_a": 3e-12, "hotspot_grid": 8,
                        "pattern_cells": [64, 64]},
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
        self.assertIn("82% of the current of the largest metal1 wire piece", text)

    def test_pin_metal_sentence_only_above_half(self):
        self.assertTrue(any("nearly as much current" in s for s in em_ranking.build_answers(_result(pin_a=8e-6))))
        self.assertFalse(any("nearly as much current" in s for s in em_ranking.build_answers(_result(pin_a=4e-6))))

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

    def test_no_bump_line_says_the_design_pins_are_not_supply_points(self):
        text = em_ranking.supply_sentence(_result({"metal4": {"total": 11, "nonzero": 0}}))
        self.assertIn("PDNSim tied every metal4 node to the supply; it reported no bump pattern", text)
        self.assertIn("power pins are not supply points in its network", text)
        self.assertIn("metal4 carries no current; current enters through the vias below it", text)
        self.assertNotIn("carries no current", em_ranking.supply_sentence(_result()))

    def test_ideal_supply_point_claim_never_appears(self):
        cases = [_result(), _result({"metal4": {"total": 11, "nonzero": 0}}), _result(bump=BUMP), _result(die=(0, 0, 400, 400), bump=BUMP)]
        for r in cases:
            for text in (em_ranking.supply_sentence(r), " ".join(em_ranking.build_answers(r))):
                self.assertNotIn("power pins were used", text)
                self.assertNotIn("ideal supply points", text)
                self.assertIn("not a real pad or bump layout", em_ranking.supply_sentence(r))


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

    def test_failed_run_shows_the_tool_log_and_script_reads_the_sdc_after_the_spef(self):
        self._results(sdc=True)

        def fake_run(cmd, **kwargs):
            with open(os.path.join(self.out, "ir_report.txt"), "w") as f:
                f.write("a\n[ERROR] net NOPE not found\n")
            return subprocess.CompletedProcess(cmd, 1, "", "")

        with mock.patch.object(extract_em_segments.subprocess, "run", side_effect=fake_run):
            with self.assertRaises(SystemExit) as cm:
                extract_em_segments.run_design("nangate45/gcd", "base", "NOPE", self.out)
        self.assertIn("net NOPE not found", str(cm.exception))
        with open(os.path.join(self.out, "run.tcl")) as f:
            tcl = f.read()
        self.assertLess(tcl.index("read_spef"), tcl.index("read_sdc /design/6_final.sdc"))
        self.assertLess(tcl.index("read_sdc"), tcl.index("analyze_power_grid"))

    def test_failed_run_removes_stale_outputs_from_an_earlier_extraction(self):
        self._results(sdc=True)
        os.makedirs(self.out)
        stale = ("meta.json", "ranking.json", "report.html", "em.rpt", "geometry.json", "run.tcl")
        for name in stale:
            open(os.path.join(self.out, name), "w").close()
        failed = subprocess.CompletedProcess([], 1, "", "")
        with mock.patch.object(extract_em_segments.subprocess, "run", return_value=failed):
            with self.assertRaises(SystemExit):
                extract_em_segments.run_design("nangate45/gcd", "base", "VDD", self.out)
        left = [n for n in stale if os.path.exists(os.path.join(self.out, n)) and os.path.getsize(os.path.join(self.out, n)) == 0]
        self.assertEqual(left, [])
        self.assertFalse(any(os.path.exists(os.path.join(self.out, n)) for n in ("meta.json", "ranking.json", "report.html")))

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
