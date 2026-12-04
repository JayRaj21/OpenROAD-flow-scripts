import contextlib
import hashlib
import html
import io
import json
import os
import re
import sys
import tempfile
import unittest
from unittest import mock

sys.dont_write_bytecode = True
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "reliability"))

import em_advise  # noqa: E402
import em_core  # noqa: E402

FORBIDDEN = (r"\bsafe", r"\bfails\b", r"reliable design", r"\byears?\b", r"\bwinner", r"\bverdict", r"(?<!not )\bsignoff",
             r"\blifetime")

REAL_FLOW = em_core.FLOW_DIR
TLEF_PATH = "platforms/sky130hd/lef/t.tlef"
DEF_PATH = "results/sky130hd/toy/base/6_final.def"
# The reviewer's pdngen run on sky130hd aes: (met4 width, met5 width) -> via4 cuts as (across met4, across met5)
REVIEWER_PDNGEN_RUN = (
    ((1.6, 1.6), (1, 1)), ((2.78, 1.6), (1, 1)), ((2.90, 1.6), (1, 1)), ((3.00, 1.6), (1, 1)),
    ((3.02, 1.6), (2, 1)), ((1.6, 3.02), (1, 2)), ((2.78, 3.02), (1, 2)), ((3.02, 3.02), (2, 2)),
)
ROUTING = """LAYER {name}
  TYPE ROUTING ;
  SPACINGTABLE
     PARALLELRUNLENGTH 0
     WIDTH 0 0.3
     WIDTH 3 0.4 ;
  DCCURRENTDENSITY AVERAGE {limit} ; # mA/um Iavg_max at Tj = 90oC
END {name}
"""
CUT = """LAYER {name}
  TYPE CUT ;
  WIDTH {width} ;
  SPACING {width} ;
  ENCLOSURE BELOW {below} {below} ;
  ENCLOSURE ABOVE {above} {above} ;
  DCCURRENTDENSITY AVERAGE {limit} ; # mA per via Iavg_max at Tj = 90oC
END {name}
"""
RULE = """VIARULE M4M5_PR GENERATE
  LAYER met4 ;
  ENCLOSURE 0.19 0.19 ;
  LAYER met5 ;
  ENCLOSURE 0.31 0.31 ;
  LAYER via4 ;
  RECT -0.4 -0.4 0.4 0.4 ;
  SPACING 1.6 BY 1.6 ;
END M4M5_PR
"""
TLEF = (ROUTING.format(name="met1", limit=2.0) + CUT.format(name="via", width=0.2, below=0.05, above=0.05, limit=0.5)
        + ROUTING.format(name="met4", limit=4.0) + CUT.format(name="via4", width=0.8, below=0.19, above=0.31, limit=2.0)
        + ROUTING.format(name="met5", limit=8.0) + RULE)
PDN = """define_pdn_grid -name {grid} -voltage_domains {CORE} -pins {met5}
add_pdn_stripe -grid {grid} -layer {met1} -width {0.48} -pitch {5.44} -followpins
add_pdn_stripe -grid {grid} -layer {met4} -width {1.600} -pitch {27.140}
add_pdn_stripe -grid {grid} -layer {met5} -width {1.600} -pitch {27.200}
add_pdn_connect -grid {grid} -layers {met1 met4}
add_pdn_connect -grid {grid} -layers {met4 met5}
"""
WIRES = [["met4", 9.2, 0.0, 10.8, 100.0], ["met4", 39.2, 0.0, 40.8, 100.0], ["met5", 0.0, 9.2, 100.0, 10.8],
         ["met5", 0.0, 39.2, 100.0, 40.8], ["met1", 0.0, 19.76, 100.0, 20.24]]


def via(x, y, metals, n_cuts):
    return {"x": x, "y": y, "n_cuts": n_cuts, "metals": metals, "cut_area_um2": 0.64 * n_cuts}


# v0: exactly half its limit; v1: below half; v2: two cuts, 60% per cut; v3: lower via, 40% per cut and 120% as a whole
VIAS = [via(10.0, 10.0, ["met4", "met5"], 1), via(40.0, 10.0, ["met4", "met5"], 1), via(10.0, 40.0, ["met4", "met5"], 2),
        via(10.0, 20.0, ["met1", "met4"], 3)]
CURRENTS = [0.001, 0.0008, 0.0024, 0.0006]
USAGE = [0.5, 0.4, 0.6, 0.4]


def make_ranking():
    units = [{"id": f"v{i}", "kind": "via", "layer": "-".join(v["metals"]), "x": v["x"], "y": v["y"], "current_a": a,
              "width_um": None} for i, (v, a) in enumerate(zip(VIAS, CURRENTS))]
    units.append({"id": "w4", "kind": "wire", "layer": "met1", "x": 50.0, "y": 20.0, "current_a": 0.000192, "width_um": 0.48})

    def top(i, n_cuts):
        return {"id": f"v{i}", "usage": USAGE[i], "offset_match": i == 2, "n_cuts": n_cuts}

    def layer(name, kind, max_usage, n_near):
        return {"layer": name, "kind": kind, "max_usage": max_usage, "n_near": n_near}

    return {
        "design": {"name": "sky130hd/toy", "tag": "base", "net": "VDD", "supply": "design", "activity_scale": 1.0},
        "checks": [{"id": "A2", "passed": None}],
        "units": units,
        "limits": {
            "temperature_c": 90.0, "near_fraction": 0.5, "via_basis": "per cut", "library_temperature_c": 25.0,
            "top": [top(2, 2), top(0, 1)], "undefined": [],
            "per_layer": [layer("met1", "wire", 0.2, 0), layer("via", "via", 0.4, 0), layer("via4", "via", 0.6, 2)],
            "not_compared": [{"layer": "met5", "kind": "wire", "reason": "supplied", "supply_points": True}],
            "derated": [{"t_c": 105, "lowest": 0.9, "highest": 1.8}],
        },
    }


def write(root, name, content):
    path = os.path.join(root, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(content if isinstance(content, str) else json.dumps(content))


def hashes(root):
    out = {}
    for folder, _, names in os.walk(root):
        for name in names:
            with open(os.path.join(folder, name), "rb") as f:
                out[os.path.join(folder, name)] = hashlib.sha256(f.read()).hexdigest()
    return out


class Case(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.run_dir = os.path.join(self._tmp.name, "run")
        self.flow = os.path.join(self._tmp.name, "flow")
        self.out = os.path.join(self._tmp.name, "out", "advice.html")
        write(self.run_dir, "ranking.json", make_ranking())
        write(self.run_dir, "geometry.json", {"wires": WIRES, "vias": VIAS})
        write(self.run_dir, "meta.json", {"design": "sky130hd/toy", "tag": "base", "tech_lef": TLEF_PATH})
        write(self.run_dir, "ir_report.txt",
              "Worstcase IR drop: 2.0e-03 V\nPercentage drop  : 0.11 %\nMaximum current    : 1.0e-03 A\n")
        write(self.flow, TLEF_PATH, TLEF)
        write(self.flow, "platforms/sky130hd/pdn.tcl", PDN)
        write(self.flow, "platforms/sky130hd/config.mk",
              "export PDN_TCL ?= $(PLATFORM_DIR)/pdn.tcl\nexport MAX_ROUTING_LAYER ?= met5\n")
        write(self.flow, "designs/sky130hd/toy/config.mk", "export DESIGN_NAME = toy\n")
        self.here = os.path.join(self._tmp.name, "here")
        write(self.here, DEF_PATH, "DESIGN toy ;\n")
        patch = mock.patch.object(em_core, "FLOW_DIR", self.here)
        patch.start()
        self.addCleanup(patch.stop)

    def run_main(self, *extra, out=None):
        with contextlib.redirect_stdout(io.StringIO()):
            em_advise.main(["--dir", self.run_dir, "--flow-dir", self.flow, "--out", out or self.out, *extra])
        with open(self.out, encoding="utf-8") as f:
            page = f.read()
        with open(os.path.join(os.path.dirname(self.out), "advice.json")) as f:
            return page, json.load(f)


class TestCutArithmetic(Case):
    def test_rule_is_read_from_the_cut_layer(self):
        rule = em_advise.cut_rule(os.path.join(self.flow, TLEF_PATH))["via4"]
        self.assertEqual(rule, {"width": 0.8, "spacing": 0.8, "enc_below": 0.19, "enc_above": 0.31})

    def test_max_cuts_boundaries(self):
        for width, enc, expected in ((1.6, 0.19, 1), (2.77, 0.19, 1), (2.78, 0.19, 2), (1.6, 0.31, 1), (3.01, 0.31, 1),
                                     (3.02, 0.31, 2), (0.5, 0.31, 0), (0.0, 0.19, 0)):
            self.assertEqual(em_advise.max_cuts(width, 0.8, 0.8, enc), expected, (width, enc))
        self.assertAlmostEqual(em_advise.min_width(2, 0.8, 0.8, 0.31), 3.02)

    def test_cuts_match_the_reviewers_pdngen_run(self):
        rule = em_advise.cut_rule(os.path.join(self.flow, TLEF_PATH))["via4"]
        for (met4, met5), expected in REVIEWER_PDNGEN_RUN:
            unit = {"strap_width_um": {"met4": met4, "met5": met5}}
            self.assertEqual(em_advise.cuts_that_fit(unit, rule), expected, (met4, met5))

    def test_widening_advice_and_caveats(self):
        page = html.unescape(self.run_main()[0])
        for text in ("widen met4 to at least 3.02 um, and/or met5 to at least 3.02 um, for 2 cuts per via (both: 4 cuts); "
                     "the cut counts were confirmed by building the grid on aes in a one-off check",
                     "3 um wide-metal threshold, above which met4 spacing rises from 0.3 to 0.4 um",
                     "met5 is also a signal routing layer (platforms/sky130hd/config.mk:2",
                     "via from 5 to 8 cuts, via2 and via3 from 4 to 7", "DRC (design rule checking) of a changed grid was not checked"):
            self.assertIn(text, page)

    def test_a_via_rule_that_disagrees_stops_the_run(self):
        write(self.flow, TLEF_PATH, TLEF.replace("SPACING 1.6 BY 1.6", "SPACING 1.7 BY 1.7"))
        with self.assertRaisesRegex(SystemExit, "different numbers"):
            self.run_main()
        self.assertFalse(os.path.exists(self.out))


class TestUsageAndGroups(Case):
    def test_usage_and_group_membership(self):
        page, data = self.run_main()
        units = {u["id"]: u for u in data["units"]}
        self.assertEqual([units[f"v{i}"]["usage"] for i in range(4)], USAGE)
        self.assertEqual(units["v2"]["n_cuts"], 2)
        self.assertEqual(units["w4"]["usage"], 0.2)
        self.assertEqual(data["groups"], {"E1": ["v2", "v0"], "E2": ["v3"], "E3": [], "E4": [], "other": []})
        self.assertEqual(units["v1"]["offset_match"], "not recorded")
        self.assertEqual(units["v2"]["strap_width_um"], {"met4": 1.6, "met5": 1.6})
        self.assertEqual(data["e1_per_met4_column_x_um"], {"10.0": 2})
        self.assertIn("v2 at x 10.00, y 40.00 um", page)
        self.assertIn("4 cuts would take v2 (x 10.00, y 40.00 um) from 60.0% to 30.0%, and 8 cuts to 15.0%", page)
        self.assertIn("this group does not apply here. The highest met1 wire usage is 20.0% (w4 at x 50.00, y 20.00 um)", page)
        self.assertIn("at 105 °C, scaling the limit with Black&#x27;s equation, the highest usage would be 90.0% to 180%", page)

    def test_near_line_moves_wires_into_their_group(self):
        _, data = self.run_main("--near", "0.2")
        self.assertEqual(data["groups"]["E3"], ["w4"])
        self.assertEqual(data["groups"]["E1"], ["v2", "v0", "v1"])

    def test_usage_that_does_not_match_the_ranking_stops_the_run(self):
        for change in (lambda s: s["top"][0].update(usage=0.61), lambda s: s["per_layer"][2].update(n_near=1),
                       lambda s: s["per_layer"][1].update(max_usage=0.41)):
            ranking = make_ranking()
            change(ranking["limits"])
            write(self.run_dir, "ranking.json", ranking)
            with self.assertRaisesRegex(SystemExit, "does not match"):
                self.run_main()
            self.assertFalse(os.path.exists(self.out))


class TestGroupingAndSpread(Case):
    def test_a_lower_via_over_its_limit_per_cut_is_not_in_e2(self):
        unit = {"kind": "via", "metals": ["met1", "met4"], "cut": "via", "usage": 1.1, "per_array_usage": 3.3}
        groups = em_advise.group_units([unit], 0.5)
        self.assertEqual((groups["E2"], groups["other"]), ([], [unit]))

    def test_rows_come_from_y(self):
        _, data = self.run_main()
        self.assertEqual(data["e1_per_met5_row_y_um"], {"10.0": 1, "40.0": 1})

    def test_both_ends_of_the_hot_estimate_are_scaled_by_the_worst_usage(self):
        page, _ = self.run_main()
        row = re.search(r"<td>E2:.*?</tr>", page).group(0)
        self.assertIn("<td>60.0% to 120%</td>", row)

    def test_clustering_within_chance_is_not_called_concentration(self):
        page = html.unescape(self.run_main()[0])
        self.assertIn("The observed 2 is within what chance gives, so it does not show that load is concentrated.", page)
        self.assertNotIn("cells near it may draw more current", page)

    def test_clustering_beyond_chance_is_a_labelled_guess(self):
        positions = [float(i) for i in range(20) for _ in range(20)]
        chance = em_advise.chance_maximum(positions, 20)
        self.assertEqual(chance, em_advise.chance_maximum(positions, 20))
        self.assertLess(chance["p95"], 20)
        text = em_advise._chance_text({"observed_max": 20, "n": 20, "n_vias": 400, **chance}, "met4 column")
        self.assertIn("A guess, not measured", text)


class TestCommands(Case):
    def test_every_command_writes_only_into_em_folders(self):
        page = html.unescape(self.run_main()[0])
        commands = re.findall(r"<code>(.*?)</code>", page)
        targets = []
        for command in commands:
            if command.startswith("make "):
                targets.append(("make", re.search(r"FLOW_VARIANT=(\S+)", command).group(1)))
            elif "extract_em_segments.py" in command:
                self.assertNotIn("--out-dir", command)
                targets.append(("extract", re.search(r"--tag (\S+)", command).group(1)))
            else:
                self.assertIn("em_ranking.py", command)
                self.assertIn("--labels util/ml/congestion/data/sky130hd_toy_base_thermal_labels.npz", command)
                folder = os.path.basename(re.search(r"--dir (\S+)", command).group(1))
                targets.append(("ranking", folder.removeprefix("sky130hd_toy_")))
        self.assertEqual(sorted(targets), sorted((tool, v) for tool in ("make", "extract", "ranking") for v in ("em_<name>", "em_ref")))


class TestBaselineSource(Case):
    def logs(self, def_text):
        write(self.flow, DEF_PATH, def_text)
        write(self.flow, "logs/sky130hd/toy/base/6_report.json",
              {"finish__timing__setup__ws": -0.169046, "finish__timing__setup__tns": -1.29205,
               "finish__timing__drv__setup_violation_count": 21, "finish__power__total": 0.5})
        write(self.flow, "logs/sky130hd/toy/base/5_2_route.json", {"detailedroute__route__net": 7})
        page, data = self.run_main()
        return html.unescape(page), {b["item"]: b for b in data["baseline"]}, data

    def test_matching_design_and_a_check_that_already_fails(self):
        page, items, data = self.logs("DESIGN toy ;\n")
        self.assertEqual(data["baseline_design_match"]["state"], "matches")
        self.assertIn("byte-identical (MD5)", page)
        self.assertIn(f"Logs and reports were read from {os.path.realpath(self.flow)}", page)
        self.assertIn("Setup timing is ALREADY FAILING: worst slack -0.169 ns, total negative slack -1.29 ns, violations 21.", page)
        self.assertIn("no worse than the figures shown", page)
        self.assertEqual(items["Total power (W)"]["value"], 0.5)
        self.assertEqual(items["Routing completion: routed net count (make must also finish without error)"]["value"], 7)
        self.assertEqual(items["VSS worst IR drop"]["status"], "unverified")
        self.assertIn("can only be judged as a count", page)
        for pattern in FORBIDDEN:
            self.assertIsNone(re.search(pattern, page, re.I), pattern)

    def test_a_different_design_is_not_comparable(self):
        page, items, data = self.logs("DESIGN other ;\n")
        self.assertEqual(data["baseline_design_match"]["state"], "differs")
        self.assertEqual(items["Setup worst slack"]["status"], "not comparable")
        self.assertEqual(items["Hold worst slack"]["status"], "unverified")
        self.assertEqual(items["VDD worst IR drop"]["status"], "recorded")
        self.assertEqual(data["already_failing"], [])

    def test_missing_files_point_to_flow_dir(self):
        self.assertIn("Files not found in the folder given by --flow-dir", html.unescape(self.run_main()[0]))
        with mock.patch.object(em_core, "FLOW_DIR", self.flow):
            self.assertIn("Files not found here; pass --flow-dir of the checkout that built the design",
                          html.unescape(self.run_main()[0]))


class TestRefusals(Case):
    def test_run_without_limits(self):
        ranking = make_ranking()
        del ranking["limits"]
        write(self.run_dir, "ranking.json", ranking)
        with self.assertRaisesRegex(SystemExit, "no comparison with current limits"):
            self.run_main()
        self.assertFalse(os.path.exists(self.out))

    def test_missing_input_file(self):
        os.remove(os.path.join(self.run_dir, "geometry.json"))
        with self.assertRaisesRegex(SystemExit, "geometry.json"):
            self.run_main()

    def test_output_under_results_is_refused(self):
        out = os.path.join(REAL_FLOW, "results", "advise_guard_test.html")
        with self.assertRaisesRegex(SystemExit, "never writes"):
            self.run_main(out=out)
        self.assertFalse(os.path.exists(out))

    def test_output_that_is_not_html_is_refused(self):
        with self.assertRaisesRegex(SystemExit, "html"):
            self.run_main(out=os.path.join(self.run_dir, "ranking.json"))


class TestPage(Case):
    def test_advice_box_comes_before_the_first_table(self):
        page, _ = self.run_main()
        self.assertLess(page.index("Advice only: nothing was changed or checked"), page.index("<table"))
        for text in ("Only the VDD net was analysed.", "every via4 current reflects that model", "fallback rule",
                     "was not computed for this run"):
            self.assertIn(text, page)

    def test_every_fix_is_marked_untested_and_no_forbidden_words(self):
        page, _ = self.run_main()
        fixes = re.findall(r"<h4>(?:Direct fixes|Fallback)</h4><ul>(.*?)</ul>", page)
        self.assertTrue(fixes)
        for block in fixes:
            for item in re.findall(r"<li>(.*?)</li>", block):
                self.assertTrue(item.startswith("Untested: "), item)
        for pattern in FORBIDDEN:
            self.assertIsNone(re.search(pattern, page, re.I), pattern)
        self.assertIsNone(re.search(r"https?:|src=|href=|@import|url\(", page))

    def test_missing_baseline_is_unverified(self):
        _, data = self.run_main()
        items = {b["item"]: b for b in data["baseline"]}
        for name, b in items.items():
            if name in ("VDD worst IR drop", "Current-limit usage of each unit"):
                self.assertEqual(b["status"], "recorded", name)
            else:
                self.assertEqual((b["value"], b["status"]), ("unverified", "unverified"), name)

    def test_present_baseline_is_recorded_and_a_missing_key_is_not(self):
        write(self.flow, DEF_PATH, "DESIGN toy ;\n")
        write(self.flow, "logs/sky130hd/toy/base/6_report.json", {"finish__timing__setup__ws": -0.5})
        write(self.flow, "reports/sky130hd/toy/base/5_route_drc.rpt", "violation type: Short\n  bbox\n")
        write(self.flow, "reports/sky130hd/toy/base/drt_antennas.log", "")
        _, data = self.run_main()
        items = {b["item"]: b["value"] for b in data["baseline"]}
        self.assertEqual({b["status"] for b in data["baseline"] if b["item"] == "Setup worst slack"}, {"recorded"})
        self.assertEqual(items["Setup worst slack"], -0.5)
        self.assertEqual(items["Hold worst slack"], "unverified")
        self.assertEqual(items["Routing DRC report"], "1 entries marked 'violation type'")
        self.assertEqual(items["Antenna report after detailed routing"], "file is empty")
        self.assertEqual(items["Power grid connectivity"], "unverified")

    def test_inputs_are_unchanged(self):
        before = hashes(self.run_dir), hashes(self.flow)
        self.run_main()
        self.assertEqual((hashes(self.run_dir), hashes(self.flow)), before)
        self.assertEqual(sorted(os.listdir(os.path.dirname(self.out))), ["advice.html", "advice.json"])


if __name__ == "__main__":
    unittest.main()
