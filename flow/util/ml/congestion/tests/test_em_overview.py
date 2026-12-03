import json
import os
import re
import sys
import tempfile
import unittest
from html.parser import HTMLParser

sys.dont_write_bytecode = True
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "reliability"))

import em_core  # noqa: E402
import em_overview  # noqa: E402

FORBIDDEN = (r"\bsafe", r"\bfails\b", r"reliable design", r"\byears?\b", r"\bwinner", r"\bverdict", r"(?<!not )\bsignoff")


class Tables(HTMLParser):
    """Cell texts of every table with an id."""

    def __init__(self, page):
        super().__init__()
        self.tables, self._table, self._cell = {}, None, None
        self.feed(page)

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self._table = self.tables.setdefault(dict(attrs).get("id"), [])
        elif tag == "tr" and self._table is not None:
            self._table.append([])
        elif tag in ("td", "th") and self._table is not None:
            self._cell = []

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._cell is not None:
            self._table[-1].append("".join(self._cell))
            self._cell = None
        elif tag == "table":
            self._table = None

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)


def unit(kind, rank, j):
    return {"kind": kind, "rank": rank, "j_ma_cm2": j, "layer": "metal1" if kind == "wire" else "metal1-metal2",
            "x": rank + 0.5, "y": 2.0, "current_a": rank / 10000}


def planned_detail(k):
    met, share = ("not met", 80.0) if k == 1 else ("met", 99.5)
    return (f"The pre-registered check (at least 99% of segments matched) is {met} by this definition ({share}%); it was replaced "
            f"after the data showed pin links are about {100 - share:.0f}% of rows.")


def ranking(name, k):
    """A synthetic ranking whose numbers all depend on k; via places 9 to 11 are tied."""
    wires = [unit("wire", r, k + 1 - r / 100) for r in range(1, 4 + k)]
    via_j = [k + 3 - r / 10 for r in range(1, 13)]
    via_j[9] = via_j[10] = via_j[8]
    vias = [unit("via", r, j) for r, j in enumerate(via_j, 1)]

    def scenario(dt, wire_changed, via_changed):
        return {"dt_c": dt, "classes": {"wire": {"changed": wire_changed}, "via": {"changed": via_changed}}}

    return {
        "design": {"name": name, "net": "VDD", "die_um": [0, 0, 10.0 * k, 20.0 * k], "supply": "design", "activity_scale": 1.0,
                   "total_current_a": 0.002 * k, "power_source": {"watts": 0.003 * k}},
        "assumptions": {"bump": None, "sources": {"total": 7 * k, "by_layer": {"metal7": 7 * k}},
                        "supply_pins": {"pins": [{"name": "VDD", "n_top_shapes": 2}]}},
        "units": wires + vias,
        "scenarios": [scenario(0, False, False), scenario(5, False, True), scenario(10, False, True),
                      scenario(20, k > 1, True), scenario(40, True, True)],
        "checks": [{"id": "A1a", "title": "Via match", "passed": True, "detail": "d"},
                   {"id": "A1b", "title": "Pin link", "passed": True, "detail": "d"},
                   {"id": "A1c", "title": "Pins left out", "passed": None, "detail": "d"},
                   {"id": "A1d", "title": "Planned match share", "passed": None, "detail": planned_detail(k)},
                   {"id": "A2", "title": "Balance", "passed": True, "detail": "d"},
                   {"id": "A2u", "title": "Unsigned", "passed": None, "status": "info", "detail": "d"},
                   {"id": "A5", "title": "Note", "passed": None, "status": "info", "detail": "d"}],
        "answers": [],
    }


def compare(name, k, reference=None):
    reference = reference or f"/base/{k}"

    def run(directory, supply, total, drop):
        return {"dir": directory, "design": name, "net": "VDD", "activity_scale": 1.0, "supply": supply,
                "sources": {"total": total}, "ir_summary": {"drop_pct": drop}, "checks": {"A1a": "pass", "A2": "pass"}}

    cls = {"spearman": 0.5 + k / 100, "worst_same": False, "margin_ref_pct": 12.5, "margin_other_pct": 8.0}
    return {
        "reference": reference, "runs": [run(reference, "design", 7 * k, 1.25 * k), run("/x/q", "quad", 4, 3.5 * k)],
        "pairs": [{"other": "/x/q", "classes": {"wire": cls, "via": dict(cls, worst_same=True)},
                   "supply_answer": {"classes": {"wire": {"kept": k, "shown": 10}, "via": {"kept": k + 3, "shown": 10}}}}],
    }


def fixtures():
    return [{"label": f"p/d{k}", "base_dir": f"/base/{k}", "ranking": ranking(f"p/d{k}", k), "compare": compare(f"p/d{k}", k),
             "nopin_bump": None} for k in (1, 2, 3)]


def write_folder(directory, name, data):
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, name), "w") as f:
        json.dump(data, f)


def render(designs):
    page = em_overview.build_html(designs)
    return page, Tables(page).tables


def row(tables, table, first):
    return next(r[1:] for r in tables[table] if r and r[0].startswith(first))


def check_row(tables, check_id):
    return next(r[1:] for r in tables["summary"] if r and r[0].endswith(f"({check_id})"))


class TestSummary(unittest.TestCase):
    def test_each_column_holds_its_own_design(self):
        _, t = render(fixtures())
        self.assertEqual(t["summary"][0][1:], ["p/d1 (VDD)", "p/d2 (VDD)", "p/d3 (VDD)"])
        self.assertEqual(row(t, "summary", "Die size"), ["10.0 x 20.0 um", "20.0 x 40.0 um", "30.0 x 60.0 um"])
        self.assertEqual(row(t, "summary", "Total power"), ["3 mW", "6 mW", "9 mW"])
        self.assertEqual(row(t, "summary", "Supply current"), ["2 mA", "4 mA", "6 mA"])
        self.assertEqual(row(t, "summary", "Wires ranked"), ["4", "5", "6"])
        self.assertEqual(row(t, "summary", "Vias ranked"), ["12", "12", "12"])
        self.assertEqual(row(t, "summary", "Worst wire J"), [f"{j} MA/cm² on metal1" for j in ("1.99", "2.99", "3.99")])
        self.assertEqual(row(t, "summary", "Worst via J"), [f"{j} MA/cm² on metal1-metal2" for j in ("3.9", "4.9", "5.9")])
        self.assertEqual(row(t, "summary", "How power enters")[1], "its own power pin (VDD); 14 supply points on metal7")

    def test_tool_default_supply_wording(self):
        r = ranking("p/d1", 1)
        r["assumptions"].update(bump={"x_pitch_um": 140.0, "size_um": 70.0}, supply_pins={"pins": []})
        self.assertEqual(em_overview.power_entry(r), "no power pin, so the tool's default bump (140 um pitch, 70 um size) is "
                                                     "assumed; 7 supply points on metal7")
        r["answers"] = ["PDNSim tied every metal7 node to the supply."]
        self.assertEqual(em_overview.power_entry(r), "no power pin, so the tool's default bump (140 um pitch, 70 um size), which "
                                                     "is larger than the whole die, makes every top-layer point a supply point; "
                                                     "7 supply points on metal7")
        designs = fixtures()
        designs[0]["ranking"] = r
        _, t = render(designs)
        self.assertEqual(t["supply-0"][1][0], "tool default (no power pin) (reference)")
        self.assertEqual(t["supply-1"][1][0], "as designed (reference)")

    def test_planned_check_footnote(self):
        page, t = render(fixtures())
        self.assertEqual(check_row(t, "A1d"),
                         ["reported: planned check not met [2]", "reported: planned check met", "reported: planned check met"])
        self.assertIn("Before seeing the data we planned to require that 99% of the tool&#x27;s report rows match a ranked wire "
                      "or via. Only 80.0% (d1) do, because the rest (about 20%) are short links inside cell pins, which this "
                      "study does not rank. We report the planned check rather than drop it;", page)
        self.assertNotIn("<td class='flag'>reported", page)

    def test_check_names_legend_and_pin_link_scope(self):
        page, t = render(fixtures())
        names = [r[0] for r in t["summary"]]
        self.assertIn("Pin links listed in the tool's report: none carries more than the busiest ranked metal1 wire [1] (A1b)",
                      names)
        self.assertIn("This does not cover the links from the power grid down to the cell pins", page)
        self.assertIn("Check results: pass:", page)
        for word in ("reported:", "info:", "not computed:"):
            self.assertIn(word, page)

    def test_failed_and_not_computed_checks(self):
        designs = fixtures()
        checks = {c["id"]: c for c in designs[1]["ranking"]["checks"]}
        checks["A2"].update(passed=False, detail="sum is off")
        checks["A1a"].update(passed=None, status="not computed", detail="no solve")
        page, t = render(designs)
        self.assertEqual(check_row(t, "A2"), ["pass", "fail [4]", "pass"])
        self.assertEqual(check_row(t, "A1a")[1], "not computed [1]")
        self.assertIn("add up to the supply current, p/d2: sum is off", page)
        self.assertEqual(check_row(t, "A2u"), ["info"] * 3)
        self.assertEqual(check_row(t, "A1c"), ["reported"] * 3)


class TestPinLinkLimit(unittest.TestCase):
    def test_figures_come_from_the_check_detail(self):
        designs = fixtures()
        for d, label in zip(designs, ("p/gcd", "p/ibex", "p/swerv")):
            d["label"] = label
        designs[0]["ranking"]["checks"][1]["detail"] = "x (reviewer's one-off check: 111% on gcd, 99.9% on ibex), so"
        page, _ = render(designs)
        self.assertIn("(111% on gcd, 99.9% on ibex; not checked on swerv), so the worst wire on this page may not be the most "
                      "stressed metal.", page)
        self.assertLess(page.index("are not in the tool&#x27;s report and are not ranked"), page.index("<ul class='limits'>"))

    def test_without_figures(self):
        page, _ = render(fixtures())
        self.assertIn("A figure for how much current they carry is not available, so the worst wire", page)


class TestMissing(unittest.TestCase):
    def test_missing_fields(self):
        designs = fixtures()
        r = designs[0]["ranking"]
        del r["design"]["power_source"], r["design"]["total_current_a"], r["design"]["die_um"], r["assumptions"]["bump"]
        r["checks"] = [c for c in r["checks"] if c["id"] != "A2"]
        del r["units"][0]["current_a"], r["scenarios"][1]["classes"]["wire"]["changed"]
        del designs[0]["compare"]["runs"][1]["ir_summary"], designs[0]["compare"]["pairs"][0]["classes"]["wire"]["spearman"]
        _, t = render(designs)
        for name in ("Die size", "Total power", "Supply current", "How power enters"):
            self.assertEqual(row(t, "summary", name)[0], "not available", name)
        self.assertEqual(check_row(t, "A2")[0], "not available")
        self.assertEqual(t["top-wire-0"][1][3], "not available")
        self.assertEqual(t["temperature"][1][2:4], ["not available", "not available"])
        self.assertEqual(t["supply-0"][2][2], "not available")
        self.assertEqual(t["supply-0"][2][5], "not available")

    def test_check_without_id(self):
        designs = fixtures()
        del designs[1]["ranking"]["checks"][4]["id"]
        _, t = render(designs)
        self.assertEqual(check_row(t, "A2"), ["pass", "not available", "pass"])
        self.assertEqual(row(t, "summary", "Check without an identifier"), ["—", "not available", "—"])

    def test_non_numeric_supply_total(self):
        designs = fixtures()
        designs[0]["ranking"]["assumptions"]["sources"]["total"] = "zzz"
        designs[0]["ranking"]["answers"] = ["PDNSim tied every metal7 node to the supply."]
        designs[0]["compare"]["runs"][0]["sources"]["total"] = "zzz"
        page, t = render(designs)
        self.assertEqual(row(t, "summary", "How power enters")[0], "its own power pin (VDD); supply points not available")
        self.assertEqual(t["supply-0"][1][1], "not available")
        self.assertNotIn("zzz", page)

    def test_check_without_a_result_is_not_a_pass(self):
        self.assertEqual(em_overview.check_status({"id": "A2", "title": "t"}), "not available")

    def test_missing_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            dirs = [os.path.join(tmp, n) for n in ("a", "b", "c")]
            page, t = render(em_overview.load_designs(dirs, dirs))
        for r in t["summary"][1:]:
            self.assertEqual([c.split(" [")[0] for c in r[1:]], ["not available"] * 3, r[0])
        self.assertNotIn("top-wire-0", t)
        self.assertNotIn("supply-0", t)
        self.assertNotIn("<rect", page)


class TestWrongFolders(unittest.TestCase):
    def assert_not_matching(self, change):
        designs = fixtures()
        change(designs[0]["compare"])
        page, t = render(designs)
        self.assertNotIn("supply-0", t)
        self.assertIn("supply-1", t)
        self.assertEqual(page.count("not a matching supply comparison"), 1)

    def test_reference_is_another_folder(self):
        self.assert_not_matching(lambda c: c.update(compare("p/d1", 1, "/base/other")))

    def test_another_design_net_or_activity(self):
        for key, value in (("design", "p/other"), ("net", "VSS"), ("activity_scale", 2.0)):
            for index in (0, 1):
                self.assert_not_matching(lambda c: c["runs"][index].update({key: value}))

    def test_reference_that_is_not_as_designed(self):
        self.assert_not_matching(lambda c: c["runs"][0].update(supply="quad"))

    def test_base_run_must_be_as_designed(self):
        for key, value in (("supply", "quad"), ("activity_scale", 2.0), ("net", "VSS"), ("supply", None)):
            data = ranking("p/d1", 1)
            data["design"][key] = value
            with tempfile.TemporaryDirectory() as tmp:
                write_folder(tmp, "ranking.json", data)
                with self.assertRaisesRegex(SystemExit, "not an as-designed VDD run"):
                    em_overview.load_designs([tmp], [tmp])

    def test_bumps_layout_has_a_name(self):
        designs = fixtures()
        designs[0]["compare"]["runs"][1].update(supply="bumps", bump_pitch_um=140.0, bump_size_um=70.0)
        _, t = render(designs)
        self.assertEqual(t["supply-0"][2][0], "assumed bumps, 140 um pitch and 70 um size")

    def test_logged_bump_sentence_only_for_the_default_pin_removed_run(self):
        def page(supply, bump):
            designs = fixtures()
            d = designs[0]
            d["label"] = d["ranking"]["design"]["name"] = "nangate45/ibex"
            d["compare"] = compare("nangate45/ibex", 1)
            d["compare"]["runs"][1]["supply"] = supply
            d["nopin_bump"] = bump
            return render(designs)[0]

        default = {"x_pitch_um": 140.0, "size_um": 70.0}
        self.assertIn("is a single bump in one corner of the die", page("nopin", default))
        for supply, bump in (("nopin", None), ("nopin", dict(default, x_pitch_um=70.0)), ("bumps", default), ("quad", default)):
            self.assertNotIn("single bump", page(supply, bump))

    def test_pin_removed_bump_pattern_is_read_from_its_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_folder(os.path.join(tmp, "n"), "ranking.json", {"assumptions": {"bump": {"size_um": 70.0}}})
            data = compare("p/d1", 1)
            data["runs"][1].update(supply="nopin", dir=os.path.join(tmp, "n"))
            write_folder(tmp, "compare.json", data)
            loaded = em_overview.load_designs([os.path.join(tmp, "absent")], [tmp])
        self.assertEqual(loaded[0]["nopin_bump"], {"size_um": 70.0})


class TestTop(unittest.TestCase):
    def test_rows_and_tie_marks(self):
        page, t = render(fixtures())
        self.assertEqual(t["top-wire-1"][1], ["1", "metal1", "1.50, 2.00", "0.1", "2.99", "", "ranks 2-3"])
        self.assertEqual(len(t["top-via-0"]), 11)
        self.assertEqual([r[5] for r in t["top-via-0"][1:]], [""] * 8 + ["tie 1", "tie 1"])
        self.assertEqual([r[6] for r in t["top-via-0"][1:]], [""] * 10)
        self.assertEqual(page.count("Place 10 falls inside a tie: 3 vias share 3.1 MA/cm²"), 1)
        self.assertEqual(page.count("Place 10 falls inside a tie"), 3)

    def test_tie_that_ends_at_tenth_place_gets_no_note(self):
        designs = fixtures()
        for d in designs:
            vias = [u for u in d["ranking"]["units"] if u["kind"] == "via"]
            vias[10]["j_ma_cm2"] = 0.1
        page, _ = render(designs)
        self.assertNotIn("falls inside a tie", page)


class TestNearTies(unittest.TestCase):
    def test_rows_within_one_percent_are_marked(self):
        designs = fixtures()
        vias = [u for u in designs[0]["ranking"]["units"] if u["kind"] == "via"]
        for u, j in zip(vias, (10.0, 10.0, 9.95, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.99, 1.0)):
            u["j_ma_cm2"] = j
        page, t = render(designs)
        self.assertEqual([r[6] for r in t["top-via-0"][1:]],
                         ["rank 3", "rank 3", "ranks 1-2", "", "", "", "", "", "", "rank 11"])
        self.assertEqual([r[5] for r in t["top-via-0"][1:]], ["tie 1", "tie 1"] + [""] * 8)
        self.assertIn("Rows within 1% of each other are also effectively interchangeable", page)
        self.assertIn("<tr class='near'><td>3</td>", page)


class TestChart(unittest.TestCase):
    def test_bar_heights_are_proportional_to_values(self):
        page, _ = render(fixtures())
        bars = [(float(y), float(h)) for y, h in re.findall(r"<rect [^>]*y='([0-9.]+)'[^>]*height='([0-9.]+)'", page)]
        values = [1.99, 3.9, 2.99, 4.9, 3.99, 5.9]
        self.assertEqual(len(bars), len(values))
        for (y, h), value in zip(bars, values):
            self.assertAlmostEqual(h / value, bars[-1][1] / values[-1], delta=0.01)
            self.assertAlmostEqual(y + h, 240, delta=0.02)
        self.assertIn("Higher current density here does not make a design less reliable; see Read this first.", page)


class TestTemperature(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(em_overview.temperature_counts(ranking("p/d1", 1), "wire"), (3, 4, 40))
        self.assertEqual(em_overview.temperature_counts(ranking("p/d2", 2), "wire"), (2, 4, 20))
        self.assertEqual(em_overview.temperature_counts(ranking("p/d1", 1), "via"), (0, 4, 5))
        _, t = render(fixtures())
        self.assertEqual(t["temperature"][1][2:4], ["3 of 4 scenarios", "40 °C"])

    def test_no_change(self):
        r = ranking("p/d1", 1)
        for s in r["scenarios"]:
            s["classes"]["wire"]["changed"] = False
        self.assertEqual(em_overview.temperature_counts(r, "wire"), (4, 4, None))

    def test_gap_comes_from_the_ranking_units_only(self):
        d = fixtures()[0]
        self.assertEqual(em_overview.near_tie_text(d["ranking"], "wire"),
                         "Nearly tied: the next lower J is 0.5% below the worst.")
        self.assertEqual(em_overview.near_tie_text(d["ranking"], "via"),
                         "Not nearly tied: the next lower J is 2.6% below the worst.")
        _, t = render(fixtures())
        self.assertEqual(t["temperature"][2][4], "Not nearly tied: the next lower J is 2.6% below the worst.")

    def test_gap_skips_the_tie_group_and_needs_units(self):
        r = ranking("p/d1", 1)
        wires = [u for u in r["units"] if u["kind"] == "wire"]
        wires[1]["j_ma_cm2"] = wires[0]["j_ma_cm2"]
        self.assertEqual(em_overview.near_tie_text(r, "wire"), "Not nearly tied: the next lower J is 1% below the worst.")
        del wires[2]["j_ma_cm2"]
        self.assertEqual(em_overview.near_tie_text(r, "wire"), "not available")

    def test_small_die_note(self):
        designs = fixtures()
        designs[0]["ranking"]["answers"] = ["This die is 36.7 um across, so the spread is not measured here."]
        page, _ = render(designs)
        self.assertIn("not measured here. A 40 °C difference across a die this small is very unlikely (a judgment, not computed here).", page)
        self.assertEqual(page.count("is very unlikely (a judgment"), 1)


class TestSupply(unittest.TestCase):
    def test_values(self):
        _, t = render(fixtures())
        self.assertEqual(t["supply-1"][1][:3], ["as designed (reference)", "14", "2.50%"])
        self.assertEqual(t["supply-1"][2], ["points near the quarter centres", "4", "7.00%", "2 of 10", "5 of 10", "0.520",
                                            "0.520", "changed", "same"])

    def test_warning_and_failed_what_if_check(self):
        designs = fixtures()
        designs[0]["compare"]["warnings"] = ["q: Worst IR drop here is 18.94%"]
        designs[0]["compare"]["runs"][1]["checks"]["A2"] = "FAIL"
        page, _ = render(designs)
        self.assertIn("Layout &#x27;points near the quarter centres&#x27;: Worst IR drop here is 18.94%", page)
        self.assertNotIn("q: Worst", page)
        self.assertIn("add up to the supply current, layout 'points near the quarter centres': fail.", page)
        self.assertIn("above 10%. That line is a judgment call; typical voltage drop budgets are tighter", page)

    def test_a_place_taken_by_an_unranked_unit_is_explained_in_plain_words(self):
        designs = fixtures()
        answer = designs[0]["compare"]["pairs"][0]["supply_answer"]
        answer["sentences"] = ["Wire: 9 of the 10 worst wires stay; Ranked only in this run: w0."]
        answer["classes"]["wire"].update(n_other_top_absent_in_ref=1, shown=10)
        page, _ = render(designs)
        self.assertIn("1 of the 10 most stressed wires was not ranked in the reference run", page)
        self.assertIn("It takes a place", page)
        self.assertNotIn("Ranked only in this run", page)
        self.assertNotIn("most stressed vias was", page)
        answer["classes"]["wire"]["n_other_top_absent_in_ref"] = 3
        page, _ = render(designs)
        self.assertIn("3 of the 10 most stressed wires were not ranked", page)
        self.assertIn("They take places", page)
        answer["classes"]["wire"]["n_other_top_absent_in_ref"] = 0
        page, _ = render(designs)
        self.assertNotIn("not ranked in the reference run", page)


class TestPage(unittest.TestCase):
    def test_no_forbidden_words_or_external_urls(self):
        page, _ = render(fixtures())
        for pattern in FORBIDDEN:
            self.assertIsNone(re.search(pattern, page, re.I), pattern)
        self.assertIsNone(re.search(r"https?:|//\w|src=|href=|@import|url\(", page))

    def test_data_strings_are_escaped(self):
        designs = fixtures()
        bad = "<script>x</script>"
        designs[0]["label"] = bad
        r = designs[0]["ranking"]
        r["units"][0]["layer"] = bad
        r["checks"][3].update(id=bad, title=bad, passed=False, detail=bad)
        r["answers"] = [f"This die is {bad}"]
        designs[1]["compare"]["warnings"] = [bad]
        designs[2]["compare"]["runs"][1]["supply"] = bad
        page, _ = render(designs)
        self.assertNotIn("<script", page)
        self.assertIn("&lt;script&gt;", page)

    def test_output_into_a_protected_folder_is_refused(self):
        out = os.path.join(em_core.FLOW_DIR, "results", "overview_guard_test.html")
        with self.assertRaises(SystemExit):
            em_overview.main(["--out", out])
        self.assertFalse(os.path.exists(out))

    def test_main_writes_the_page(self):
        with tempfile.TemporaryDirectory() as tmp:
            dirs = []
            for k in (1, 2, 3):
                d = os.path.join(tmp, str(k))
                write_folder(d, "ranking.json", ranking(f"p/d{k}", k))
                write_folder(d, "compare.json", compare(f"p/d{k}", k, d))
                dirs.append(d)
            out = os.path.join(tmp, "sub", "o.html")
            em_overview.main(["--out", out, "--base", *dirs, "--supply", *dirs])
            with open(out, encoding="utf-8") as f:
                self.assertEqual(f.read(), em_overview.build_html(fixtures()))


@unittest.skipUnless(all(os.path.exists(os.path.join(d, "ranking.json")) for d in em_overview.BASE_DIRS)
                     and all(os.path.exists(os.path.join(d, "compare.json")) for d in em_overview.SUPPLY_DIRS),
                     "real run folders are absent")
class TestRealFolders(unittest.TestCase):
    def test_page_matches_the_stored_values(self):
        designs = em_overview.load_designs(em_overview.BASE_DIRS, em_overview.SUPPLY_DIRS)
        page, t = render(designs)
        for column, d in enumerate(designs, 1):
            units = d["ranking"]["units"]
            for kind, label in (("wire", "Worst wire J"), ("via", "Worst via J")):
                worst = max(u["j_ma_cm2"] for u in units if u["kind"] == kind)
                self.assertTrue(t["summary"][0][column].startswith(d["ranking"]["design"]["name"]))
                self.assertTrue(row(t, "summary", label)[column - 1].startswith(f"{worst:.4g} MA/cm²"))
        for pattern in FORBIDDEN:
            self.assertIsNone(re.search(pattern, page, re.I), pattern)
        self.assertNotIn("not a matching supply comparison", page)
        self.assertIn("(111% on gcd, 99.9% on ibex; not checked on swerv)", page)
        for index in range(3):
            self.assertIn(f"supply-{index}", t)


if __name__ == "__main__":
    unittest.main()
