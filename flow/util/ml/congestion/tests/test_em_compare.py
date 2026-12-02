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
    order = sorted(range(len(js)), key=lambda i: -js[i])
    units = {f"{prefix}{i}": {"kind": kind, "j": j, "layer": "metal1", "x": float(i), "y": 0.0, "rank": order.index(i) + 1}
             for i, j in enumerate(js)}
    return {"dir": f"/x/{name}", "design": design, "tag": "base", "net": net, "net_type": net_type, "activity_scale": scale,
            "total_current_a": total, "power_source": {"file": "power_report.txt", "digits": 9}, "geometry_key": geometry_key, "units": units, "checks": {"A1a": "pass", "A2": "pass", "A2u": "info"}}


TEN = [float(i) for i in range(1, 11)]


def ranked_run(order, kind="wire", name="run", supply="design", total=1.0, ir=None, sources=None):
    """A run whose units hold the given ids, best first."""
    run = make_run([], name=name, total=total)
    run["units"] = {i: {"kind": kind, "j": float(len(order) - pos), "layer": "metal1", "x": float(pos), "y": 0.0, "rank": pos + 1}
                    for pos, i in enumerate(order)}
    run.update({"supply": supply, "ir_summary": ir, "sources": sources})
    return run


def ids(*numbers, prefix="w"):
    return [f"{prefix}{n}" for n in numbers]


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
        self.assertEqual((row["A1a"], row["A2"], row["A2u"], row["net"], row["scale"]), ("pass", "pass", "info", "VDD", 1.0))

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
        units = [{"id": f"w{i}", "kind": "wire", "layer": "metal1", "x": 1.0, "y": 2.0, "j_ma_cm2": float(i + 1), "rank": 4 - i} for i in range(4)]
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
        self.assertEqual(run["units"]["w3"], {"kind": "wire", "j": 4.0, "layer": "metal1", "x": 1.0, "y": 2.0, "rank": 1})
        self.assertEqual((run["supply"], run["ir_summary"], run["sources"]), ("design", None, None))
        self.assertEqual(run["checks"], {"A1a": "pass", "A5": "info"})

    def test_an_a2_verdict_without_signed_data_is_read_as_not_computed(self):
        d = self._dir("a")
        path = os.path.join(d, "ranking.json")
        with open(path) as f:
            ranking = json.load(f)
        for check, want in (({"passed": True}, "not computed"), ({"passed": False}, "not computed"),
                            ({"passed": True, "pairs": []}, "pass"), ({"passed": False, "pairs": []}, "FAIL"),
                            ({"passed": None, "status": "not computed"}, "not computed")):
            with open(path, "w") as f:
                json.dump(dict(ranking, checks=[{"id": "A1a", "passed": True}, dict(check, id="A2")]), f)
            run = em_compare.load_run(d)
            self.assertEqual((run["checks"]["A2"], run["checks"]["A1a"]), (want, "pass"), check)
            self.assertEqual(em_compare.summary_rows([run])[0]["A2"], want)

    def test_a_run_without_a2_entries_shows_not_computed_never_none(self):
        run = em_compare.load_run(self._dir("a"))
        row = em_compare.summary_rows([run])[0]
        self.assertEqual((row["A2"], row["A2u"]), ("not computed", "not computed"))
        text = em_compare.build_html(em_compare.build_compare([self._dir("b"), self._dir("c")]))
        self.assertIn("<td>not computed</td><td>not computed</td></tr>", text)
        self.assertNotIn("<td>None</td>", text.split("<th>A1a</th>")[1])

    def test_the_remedy_depends_on_the_solve_files_and_the_ranking_age(self):
        d = self._dir("a")
        path = os.path.join(d, "ranking.json")
        with open(path) as f:
            ranking = json.load(f)

        def remedy(check):
            with open(path, "w") as f:
                json.dump(dict(ranking, checks=[dict(check, id="A2")]), f)
            run = em_compare.load_run(d)
            run.update(supply="nopin", ir_summary=None, sources=None)
            text = " ".join(em_compare.supply_answer(run, run, {})["sentences"])
            self.assertIn(f"was not computed for run a ({run['a2_remedy']}).", text)
            return run["a2_remedy"]

        old, new = {"passed": True}, {"passed": None, "status": "not computed"}
        for check in (old, new):
            self.assertEqual(remedy(check), "no circuit solve in the folder; re-run extraction")
        for name in ("via_flow.csv", "solve.json"):
            open(os.path.join(d, name), "w").close()
        self.assertEqual(remedy(old), "the ranking is older than this check; re-run the ranking")
        self.assertEqual(remedy(new), "the circuit solve could not be used; see that run's report")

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


class TestRankMoves(unittest.TestCase):
    REF = ranked_run(ids(*range(1, 13)))

    def test_missing_unit_has_no_rank_and_the_kept_count_leaves_it_out(self):
        other = ranked_run(ids(2, 1, 3, 4, 6, 7, 8, 9, 10, 11, 12))
        moves = em_compare.rank_moves(self.REF, other, "wire")
        self.assertEqual([m["id"] for m in moves], ids(*range(1, 11)))
        self.assertEqual([(m["id"], m["ref_rank"], m["other_rank"]) for m in moves][:6],
                         [("w1", 1, 2), ("w2", 2, 1), ("w3", 3, 3), ("w4", 4, 4), ("w5", 5, None), ("w6", 6, 5)])
        self.assertIsNone(moves[4]["j_other"])
        self.assertEqual(moves[0]["j_ref"], 12.0)
        self.assertEqual(moves[0]["j_other"], 10.0)
        self.assertEqual(em_compare.kept_in_top(moves, 10), 9)

    def test_a_unit_pushed_below_the_top_ten_is_not_kept(self):
        other = ranked_run(ids(2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 1))
        moves = em_compare.rank_moves(self.REF, other, "wire")
        self.assertEqual(moves[0]["other_rank"], 11)
        self.assertEqual(em_compare.kept_in_top(moves, 10), 8)

    def test_other_run_top_units_missing_from_the_reference_are_counted(self):
        other = ranked_run(["m0"] + ids(*range(1, 11)))
        self.assertEqual(em_compare.n_other_top_absent_in_ref(self.REF, other, "wire"), 1)
        self.assertEqual(em_compare.n_other_top_absent_in_ref(self.REF, self.REF, "wire"), 0)

    def test_swapping_reference_and_other_changes_the_answer(self):
        other = ranked_run(ids(3, 2, 1))
        forward = em_compare.rank_moves(self.REF, other, "wire")
        backward = em_compare.rank_moves(other, self.REF, "wire")
        self.assertEqual((len(forward), em_compare.kept_in_top(forward, 10)), (10, 3))
        self.assertEqual((len(backward), em_compare.kept_in_top(backward, 10)), (3, 3))
        self.assertEqual(forward[0]["other_rank"], 3)
        self.assertEqual(backward[0]["other_rank"], 3)
        self.assertIsNone(forward[9]["other_rank"])

    def test_fewer_units_than_n_gives_fewer_moves(self):
        self.assertEqual(len(em_compare.rank_moves(ranked_run(ids(1, 2, 3)), ranked_run(ids(3, 2, 1)), "wire")), 3)

    def test_a_class_missing_in_the_other_run_ranks_nothing(self):
        moves = em_compare.rank_moves(self.REF, ranked_run(["v0"], kind="via"), "wire")
        self.assertTrue(all(m["other_rank"] is None for m in moves))


class TestSupplyAnswer(unittest.TestCase):
    IR_REF = {"worst_drop_v": 0.0112, "drop_pct": 1.02, "max_current_a": 1.9e-3}
    IR_NEW = {"worst_drop_v": 0.208, "drop_pct": 18.94, "max_current_a": 2.0e-3}

    def _answer(self, other_order, ref_order=None, **kw):
        ref = ranked_run(ref_order or ids(*range(1, 13)), ir=self.IR_REF, sources={"total": 240, "by_layer": {"metal7": 240}, "points_um": []})
        other = ranked_run(other_order, supply="nopin", name="x_nopin", ir=self.IR_NEW,
                           sources={"total": 18, "by_layer": {"metal7": 18}, "points_um": []}, **kw)
        pair = {"wire": em_compare.compare_pair(ref, other, "wire")}
        return em_compare.supply_answer(ref, other, pair), ref, other

    def test_block_carries_title_current_ratio_drop_and_source_counts(self):
        answer, _, _ = self._answer(ids(*range(1, 13)))
        text = " ".join(answer["sentences"])
        self.assertEqual(answer["title"], "Does the list of worst wires and vias survive a different supply layout?")
        self.assertIn("Total supply current is 1.000x the reference", text)
        self.assertIn("Worst IR drop: 1.02% in the reference and 18.94% in this run", text)
        self.assertIn("Supply points: 240 in the reference and 18 in this run", text)
        self.assertIn("10 of the 10 worst wires stay in the top 10 (most stay)", text)
        self.assertIn("what-if", text)
        for word in ("realistic", "lifetime", "signoff"):
            self.assertNotIn(word, text)

    def test_wording_follows_the_thresholds(self):
        most_stay = self._answer(ids(2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 1, 10))[0]["classes"]["wire"]
        self.assertEqual((most_stay["kept"], most_stay["reading"]), (8, "most stay"))
        leave = self._answer(ids(11, 12, 1, 2, 3))[0]["classes"]["wire"]
        self.assertEqual((leave["kept"], leave["reading"]), (3, "most leave"))
        mid = self._answer(ids(1, 2, 3, 4, 5))[0]["classes"]["wire"]
        self.assertEqual((mid["kept"], mid["reading"]), (5, "about half stay"))

    def test_moved_units_are_named_by_rank_and_missing_ones_say_not_ranked(self):
        answer, _, _ = self._answer(ids(2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 1))
        text = " ".join(answer["sentences"])
        self.assertIn("8 of the 10 worst wires stay in the top 10 (most stay); the rest move to ranks 11, not ranked.", text)

    def test_counts_only_in_one_run_and_the_other_runs_unranked_worst_unit(self):
        answer, _, _ = self._answer(["m0", "m1"] + ids(*range(1, 11)))
        text = " ".join(answer["sentences"])
        self.assertIn("2 wires are ranked only in the reference and 2 only in this run", text)
        self.assertIn("The worst wire here (m0) carries no current in the reference run (as designed).", text)
        self.assertIn("Ranked only in this run: m0, m1.", text)
        self.assertIn("Ranked only in the reference: w11, w12.", text)
        self.assertEqual(answer["classes"]["wire"]["n_other_top_absent_in_ref"], 2)

    def test_the_reference_label_is_its_own_scenario_when_it_is_not_the_design_run(self):
        ref = ranked_run(ids(1, 2, 3), supply="nopin", name="r_nopin")
        other = ranked_run(["m0"] + ids(1, 2, 3), supply="quad", name="o_quad")
        text = " ".join(em_compare.supply_answer(ref, other, {"wire": em_compare.compare_pair(ref, other, "wire")})["sentences"])
        self.assertIn("carries no current in the reference run (a layout with the design's own pin removed).", text)
        self.assertNotIn("as designed", text)

    def test_unit_ids_ranked_in_one_run_only_are_listed_and_capped_at_30(self):
        ref = ranked_run(ids(1, 2) + ids(*range(100, 105)))
        other = ranked_run(ids(1, 2) + [f"m{i:02d}" for i in range(35)], supply="nopin", name="o_nopin")
        answer = em_compare.supply_answer(ref, other, {"wire": em_compare.compare_pair(ref, other, "wire")})
        text = " ".join(answer["sentences"])
        self.assertIn("Ranked only in the reference: w100, w101, w102, w103, w104.", text)
        self.assertIn("Ranked only in this run: " + ", ".join(f"m{i:02d}" for i in range(30)) + " and 5 more.", text)
        self.assertNotIn("m30", text)
        with mock.patch.object(em_compare, "load_run", side_effect=[ref, other]):
            html_text = em_compare.build_html(em_compare.build_compare(["r", "o"]))
        self.assertIn("Ranked only in the reference: w100", html_text)

    def test_activity_pair_sentences_also_list_the_ids(self):
        ref, other = ranked_run(ids(1, 2, 3)), ranked_run(ids(1, 2, 9), name="o")
        sentences = em_compare.pair_sentences(ref, other, {"wire": em_compare.compare_pair(ref, other, "wire")})
        self.assertTrue(any("Ranked only in the reference: w3. Ranked only in this run: w9." in t for t in sentences))

    def test_a_failed_or_missing_a2_in_either_run_is_named_with_that_run(self):
        a2 = "A2, the signed check that via currents add up to the supply current,"
        tails = {"FAIL": " fails for run {}.",
                 "not computed": " was not computed for run {} (re-run the ranking; if there is no circuit solve, re-extract)."}
        for status, tail in tails.items():
            for failing in ("ref", "other", "both", "none"):
                ref, other = ranked_run(ids(1, 2, 3), name="r_base"), ranked_run(ids(1, 2, 3), supply="nopin", name="o_nopin")
                if failing in ("ref", "both"):
                    ref["checks"]["A2"] = status
                if failing in ("other", "both"):
                    other["checks"]["A2"] = status
                text = " ".join(em_compare.supply_answer(ref, other, {"wire": em_compare.compare_pair(ref, other, "wire")})["sentences"])
                self.assertEqual(text.count(a2), {"ref": 1, "other": 1, "both": 2, "none": 0}[failing])
                self.assertEqual(a2 + tail.format("r_base") in text, failing in ("ref", "both"))
                self.assertEqual(a2 + tail.format("o_nopin") in text, failing in ("other", "both"))
                self.assertNotIn("without sign", text)

    def test_the_html_table_has_a_column_for_each_a2_entry(self):
        ref = ranked_run(ids(1, 2, 3))
        ref["checks"]["A2"] = "not computed"
        with mock.patch.object(em_compare, "load_run", side_effect=[ref, ranked_run(ids(1, 2, 3), name="o")]):
            text = em_compare.build_html(em_compare.build_compare(["r", "o"]))
        self.assertIn("<th>A2 (signed via current check)</th><th>A2u (via currents added without sign)</th></tr>", text)
        self.assertIn("<td>pass</td><td>not computed</td><td>info</td></tr>", text)

    def test_no_such_sentence_when_the_worst_unit_is_ranked_as_designed(self):
        answer, _, _ = self._answer(ids(*range(1, 13)))
        self.assertNotIn("carries no current in the as-designed run", " ".join(answer["sentences"]))

    def test_build_compare_adds_the_block_only_when_the_supply_differs(self):
        ref = ranked_run(ids(1, 2, 3))
        same = ranked_run(ids(1, 2, 3), name="same")
        other = ranked_run(ids(1, 2, 3), name="other_nopin", supply="nopin")
        with mock.patch.object(em_compare, "load_run", side_effect=[ref, same, other]):
            report = em_compare.build_compare(["r", "s", "o"])
        self.assertNotIn("supply_answer", report["pairs"][0])
        self.assertIn("supply_answer", report["pairs"][1])
        json.dumps(report, allow_nan=False)
        text = em_compare.build_html(report)
        self.assertIn("Does the list of worst wires and vias survive a different supply layout?", text)
        self.assertIn("<th>Rank in this run</th>", text)

    def test_html_table_says_why_a_unit_has_no_rank(self):
        ref = ranked_run(ids(1, 2, 3))
        other = ranked_run(ids(1, 3), name="o_nopin", supply="nopin")
        with mock.patch.object(em_compare, "load_run", side_effect=[ref, other]):
            report = em_compare.build_compare(["r", "o"])
        self.assertIn("not ranked (no current above the zero threshold)", em_compare.build_html(report))

    def test_summary_rows_carry_supply_drop_and_source_count(self):
        ref = ranked_run(ids(1, 2), ir=self.IR_REF, sources={"total": 240, "by_layer": {"metal7": 240}, "points_um": []})
        new = ranked_run(ids(1, 2), supply="quad", ir=self.IR_NEW)
        rows = em_compare.summary_rows([ref, new])
        self.assertEqual((rows[0]["supply"], rows[0]["drop_pct"], rows[0]["worst_drop_v"], rows[0]["sources_total"]), ("design", 1.02, 0.0112, 240))
        self.assertEqual((rows[1]["supply"], rows[1]["drop_pct"], rows[1]["sources_total"]), ("quad", 18.94, None))
        self.assertEqual(em_compare.summary_rows([make_run(TEN)])[0]["drop_pct"], None)


def tied_run(js, name="run", supply="design"):
    """A via-only run: unit v<i> has J js[i]; rank follows J, ties by position."""
    run = make_run([], kind="via", name=name)
    order = sorted(range(len(js)), key=lambda i: -js[i])
    run["units"] = {f"v{i}": {"kind": "via", "j": js[i], "layer": "metal1-metal2", "x": float(i), "y": 0.0, "rank": order.index(i) + 1}
                    for i in range(len(js))}
    run.update({"supply": supply, "ir_summary": None, "sources": None})
    return run


class TestTieAwareReading(unittest.TestCase):
    REF_J = [10.0] * 3 + [9.0] * 3 + [8.0] * 3 + [7.0] * 3 + [6.0] * 3

    def _answer(self, other_order, ref=None):
        ref = ref or tied_run(self.REF_J)
        other = ranked_run(other_order, kind="via", supply="nopin", name="o_nopin")
        info = em_compare.supply_answer(ref, other, {"via": em_compare.compare_pair(ref, other, "via")})
        return info, " ".join(info["sentences"])

    def _moved_order(self):
        order = ["v0", "v1"] + [f"x{i}" for i in range(8)] + [f"v{i}" for i in range(2, 8)] + [f"x{i}" for i in range(8, 16)] + ["v8", "v9"]
        return order + [f"v{i}" for i in range(10, 15)]

    def test_a_cut_inside_a_tie_and_units_close_to_the_top_are_stated_in_numbers(self):
        info, text = self._answer(self._moved_order())
        self.assertIn("The reference's top-10 cut falls inside a group of 3 vias tied at 7 MA/cm², so which of them count as top 10 is arbitrary.", text)
        self.assertIn("6 of the 10 moved to ranks 11-20 (close to the top); 2 moved beyond rank 20 or are not ranked.", text)
        self.assertIn("The 10 worst vias have 4 distinct J values (a stack of vias shares one J); their median rank in this run is 13.5.", text)
        self.assertIn("(most leave)", text)
        v = info["classes"]["via"]
        self.assertEqual((v["cut_in_tie"], v["tie_size"], v["n_near"], v["n_far"], v["distinct_j_top"], v["median_rank"]), (True, 3, 6, 2, 4, 13.5))
        self.assertIn("the words ignore ties and how far a unit moved", text)

    def test_no_tie_clause_without_a_tie_at_the_cut_and_no_near_clause_when_few_are_near(self):
        ref = tied_run([float(30 - i) for i in range(30)])
        info, text = self._answer([f"v{i}" for i in range(30)], ref)
        self.assertNotIn("cut falls inside", text)
        self.assertNotIn("close to the top", text)
        self.assertIn("The 10 worst vias have 10 distinct J values", text)
        self.assertFalse(info["classes"]["via"]["cut_in_tie"])

    def test_the_distinct_j_sentence_is_for_vias_only(self):
        ref, other = ranked_run(ids(*range(1, 13))), ranked_run(ids(*range(1, 13)), supply="nopin", name="o")
        text = " ".join(em_compare.supply_answer(ref, other, {"wire": em_compare.compare_pair(ref, other, "wire")})["sentences"])
        self.assertNotIn("distinct J values", text)

    def test_units_not_ranked_in_the_other_run_count_as_far_and_stay_out_of_the_median(self):
        ref = tied_run([float(30 - i) for i in range(30)])
        info, text = self._answer(["v0", "v1"])
        v = info["classes"]["via"]
        self.assertEqual((v["n_near"], v["n_far"], v["median_rank"]), (0, 8, 1.5))

    def test_cut_info_handles_a_class_with_fewer_units_than_the_cut(self):
        ref = tied_run([3.0, 2.0])
        moves = em_compare.rank_moves(ref, ref, "via")
        info = em_compare.cut_info(ref, moves, "via")
        self.assertFalse(info["cut_in_tie"])
        self.assertEqual(info["distinct_j_top"], 2)


def supply_run(order, name, supply, nodes, drop, total=None):
    """A run on a 100 um die whose supply nodes are at the given (x, y) places."""
    sources = {"total": total or len(nodes), "by_layer": {"metal7": total or len(nodes)}, "points_um": [["metal7", x, y] for x, y in nodes]}
    run = ranked_run(order, name=name, supply=supply, sources=sources, ir={"drop_pct": drop, "worst_drop_v": drop / 100})
    run["die_um"] = [0.0, 0.0, 100.0, 100.0]
    return run


def bump_run(order, pitch, total, name, nodes=((50.0, 50.0),), drop=1.0):
    run = supply_run(order, name, "bumps", nodes, drop, total)
    run.update(bump_pitch_um=pitch, bump_size_um=pitch / 2, bump_factor="3x")
    return run


class TestBumpScan(unittest.TestCase):
    def setUp(self):
        grid = [(x, y) for x in (10.0, 30.0, 50.0, 70.0, 90.0) for y in (10.0, 30.0, 50.0, 70.0, 90.0)]
        self.ref = supply_run(ids(*range(1, 21)), "ref", "design", grid, 1.0)
        self.fine = bump_run(ids(*range(1, 21)), 35.0, 40, "p35", [(25.0, 25.0), (75.0, 75.0), (25.0, 75.0)], 3.0)
        self.mid = bump_run(ids(*range(6, 21), *range(1, 6)), 70.0, 16, "p70", [(50.0, 50.0), (52.0, 50.0)], 4.0)
        self.coarse = bump_run(ids(*range(11, 21), *range(1, 11)), 140.0, 18, "p140", [(5.0, 5.0)], 18.0)
        self.runs = [self.ref, self.coarse, self.fine, self.mid]

    def test_rows_are_sorted_by_pitch_and_the_smallest_is_the_finest(self):
        rows = em_compare.scan_rows(self.ref, self.runs)
        self.assertEqual([(r["pitch_um"], r["size_um"]) for r in rows], [(35.0, 17.5), (70.0, 35.0), (140.0, 70.0)])
        self.assertEqual([r["kept_vs_finest_wire"] for r in rows], ["—", 5, 0])
        self.assertEqual([r["kept_vs_ref_wire"] for r in rows], [10, 5, 0])
        self.assertEqual([r["sources_total"] for r in rows], [40, 16, 18])
        self.assertEqual((rows[1]["worst_wire_id"], rows[1]["sources_by_layer"]), ("w6", {"metal7": 16}))
        self.assertAlmostEqual(rows[0]["spearman_vs_ref_wire"], 1.0)
        self.assertEqual((rows[0]["kept_vs_ref_via"], rows[0]["worst_via_id"], rows[0]["A2"]), (None, None, "pass"))

    def test_fewer_than_two_comparable_bump_runs_give_no_scan(self):
        self.assertEqual(em_compare.scan_rows(self.ref, [self.ref, self.fine]), [])
        self.assertEqual(em_compare.scan_rows(self.ref, [self.ref, self.fine, dict(self.mid, geometry_key="other")]), [])

    def _sentences(self):
        return em_compare.scan_sentences(self.ref, self.runs, em_compare.scan_rows(self.ref, self.runs))

    def test_nodes_closer_than_the_bump_size_in_both_directions_are_one_bump(self):
        points = [["metal7", x, y] for x, y in ((10.0, 10.0), (44.0, 10.0), (27.0, 44.0), (80.0, 10.0), (10.0, 90.0))]
        self.assertEqual(em_core.bump_centres(points, 35.0), [[10.0, 90.0], [27.0, 27.0], [80.0, 10.0]])
        self.assertEqual(len(em_core.bump_centres(points, 17.0)), 5)
        self.assertEqual(len(em_core.bump_centres([["metal7", 0.0, 0.0], ["metal7", 35.0, 0.0]], 35.0)), 2)
        self.assertEqual(em_core.bump_centres([], 35.0), [])

    def test_a_node_between_two_groups_joins_them(self):
        points = [["metal7", x, 0.0] for x in (0.0, 60.0, 30.0)]
        self.assertEqual(em_core.bump_centres(points, 35.0), [[30.0, 0.0]])

    def test_distance_from_the_die_to_the_nearest_node(self):
        out = em_core.supply_distance([0.0, 0.0, 10.0, 10.0], [["metal7", 0.0, 0.0]], n=2)
        self.assertAlmostEqual(out["mean_um"], (0 + 10 + 10 + 200 ** 0.5) / 4)
        self.assertAlmostEqual(out["max_um"], 200 ** 0.5)
        corners = [["metal7", x, y] for x in (0.0, 10.0) for y in (0.0, 10.0)]
        self.assertEqual(em_core.supply_distance([0.0, 0.0, 10.0, 10.0], corners, n=2), {"mean_um": 0.0, "max_um": 0.0})
        self.assertIsNone(em_core.supply_distance([0.0, 0.0, 10.0, 10.0], []))

    def test_rows_and_reference_carry_bumps_and_distances(self):
        rows = em_compare.scan_rows(self.ref, self.runs)
        self.assertEqual([r["bumps_kept"] for r in rows], [3, 1, 1])
        self.assertEqual(rows[1]["bump_centres_um"], [[51.0, 50.0]])
        self.assertTrue(rows[0]["dist_mean_um"] < rows[1]["dist_mean_um"] < rows[2]["dist_mean_um"] < rows[2]["dist_max_um"])
        reference = em_compare.scan_reference(self.ref)
        self.assertEqual((reference["bumps_kept"], reference["drop_pct"]), (None, 1.0))
        self.assertLess(reference["dist_mean_um"], rows[0]["dist_mean_um"])
        self.assertIsNone(em_compare.scan_reference(self.fine))

    def test_layout_and_convergence_sentences(self):
        sentences = self._sentences()
        self.assertEqual(sentences[0], (
            "Supply nodes are top-layer nodes under the bumps PDNSim kept, not bumps. PDNSim keeps only some bump sites (its "
            "'reduction factor of 3x') at fixed positions, so changing the pitch also changes how many bumps there are and where "
            "they sit (here 3, 1 and 1 bumps). Differences between rows reflect those particular layouts, chiefly how far the die "
            "is from its nearest bump, and cannot be read as an effect of pitch."))
        self.assertEqual(sentences[1], "Three pitches, one bump position pattern each, with bump count and position changing along "
                                       "with pitch; this is not a convergence study.")
        self.assertEqual(len(sentences), 2)

    def test_distance_clause_is_left_out_when_distance_does_not_order_the_drop(self):
        for run, drop in ((self.mid, 2.0), (self.ref, 3.5), (self.mid, 3.0)):
            kept = run["ir_summary"]["drop_pct"]
            run["ir_summary"]["drop_pct"] = drop
            text = self._sentences()[0]
            self.assertNotIn("chiefly", text)
            self.assertIn("those particular layouts and cannot be read as an effect of pitch.", text)
            run["ir_summary"]["drop_pct"] = kept
        self.mid["ir_summary"] = None
        self.assertNotIn("chiefly", self._sentences()[0])

    def test_high_drop_runs_are_warned_on_the_comparison_page(self):
        for run in self.runs:
            run.update(a2_remedy="", top_layer="metal7", grid_rows={})
        with mock.patch.object(em_compare, "load_run", side_effect=self.runs):
            report = em_compare.build_compare(["ref", "p140", "p35", "p70"])
        self.assertEqual(len(report["warnings"]), 1)
        self.assertTrue(report["warnings"][0].startswith("p140: Worst IR drop here is 18.00%"))
        self.assertIn("p140: Worst IR drop here is 18.00%", em_compare.build_html(report))

    def test_tied_via_stacks_are_stated_beside_the_table(self):
        for run in (self.ref, self.fine):
            run["units"].update({f"v{i}": {"kind": "via", "j": float(3 - i // 4), "layer": "via1", "x": 0.0, "y": 0.0, "rank": i + 1}
                                 for i in range(12)})
        tie = self._sentences()[2]
        self.assertIn("distinct J values among the 10 worst vias: 3 in the reference and 3 in the finest-pitch run", tie)
        self.assertIn("cut falls inside a tie for vias in the reference and in the finest-pitch run, so read", tie)

    def test_a_tie_in_any_scan_row_is_named(self):
        self.coarse["units"].update({f"v{i}": {"kind": "via", "j": 1.0, "layer": "via1", "x": 0.0, "y": 0.0, "rank": i + 1}
                                     for i in range(12)})
        self.assertEqual(self._sentences()[2], "The top-10 cut falls inside a tie for vias in the 140/70 um run, so read the kept "
                                               "counts with that in mind.")

    def test_report_and_page_carry_the_scan_and_the_pitch_labels(self):
        for run in self.runs:
            run.update(a2_remedy="", top_layer="metal7", grid_rows={})
        with mock.patch.object(em_compare, "load_run", side_effect=self.runs):
            report = em_compare.build_compare(["ref", "p140", "p35", "p70"])
        self.assertEqual([r["pitch_um"] for r in report["scan"]], [35.0, 70.0, 140.0])
        page = em_compare.build_html(report)
        self.assertIn("<h2>Bump-pitch scan</h2>", page)
        self.assertIn("<td>bumps 35/17.5</td>", page)
        self.assertIn("bumps at 70 um pitch and 35 um size", " ".join(s for p in report["pairs"] for s in p["supply_answer"]["sentences"]))

    def test_no_scan_section_without_bump_runs(self):
        with mock.patch.object(em_compare, "load_run", side_effect=[self.ref, ranked_run(ids(1, 2), supply="design", name="b")]):
            report = em_compare.build_compare(["a", "b"])
        self.assertNotIn("scan", report)
        self.assertNotIn("Bump-pitch scan", em_compare.build_html(report))


def site(sites=4, confirmed=True):
    return {"sites": sites, "confirmed": confirmed}


class TestBumpIntervalScan(unittest.TestCase):
    def setUp(self):
        TestBumpScan.setUp(self)
        for run, check in ((self.fine, site(36)), (self.mid, site(9)), (self.coarse, site(4))):
            run.update(bump_interval=1, bump_sites=check, a2_remedy="", top_layer="metal7", grid_rows={})
        self.ref.update(a2_remedy="", top_layer="metal7", grid_rows={})

    def _first(self):
        return em_compare.scan_sentences(self.ref, self.runs, em_compare.scan_rows(self.ref, self.runs))[0]

    def _report(self):
        with mock.patch.object(em_compare, "load_run", side_effect=self.runs):
            return em_compare.build_compare(["ref", "p140", "p35", "p70"])

    def test_every_site_kept_with_the_changes_that_remain_and_the_distance_order(self):
        self.assertEqual(self._first(), (
            "Supply nodes are top-layer nodes PDNSim tied to the supply for its bumps, not bumps. With bump interval 1 PDNSim tied "
            "supply nodes to every bump site with its centre on the die in every row (sites: 36, 9 and 4), by a rule inferred from "
            "the exported circuit, not from PDNSim's source, that reproduces each row's supply-node set exactly. Changing the pitch "
            "still changes how many bump sites are on the die and where the pattern sits relative to the die edge, so differences "
            "between rows are not an effect of pitch alone. Mean distance to a supply node orders the rows the same way as worst IR "
            "drop."))
        self.assertNotIn("keeps only some", " ".join(self._report()["scan_sentences"]))

    def test_the_distance_sentence_needs_the_data(self):
        self.mid["ir_summary"]["drop_pct"] = 2.0
        self.assertNotIn("Mean distance", self._first())

    def test_a_row_that_is_not_confirmed_stops_the_claim(self):
        for check in (site(9, False), None):
            self.mid["bump_sites"] = check
            text = self._first()
            self.assertIn("is not confirmed for the 70/35 um row, so it is not confirmed that every bump site was kept there.", text)
            self.assertNotIn("every bump site with its centre on the die", text)

    def test_other_intervals_claim_nothing_about_sites(self):
        for run in (self.fine, self.mid, self.coarse):
            run["bump_interval"] = 3
            del run["bump_sites"]
        text = self._first()
        self.assertIn("With bump interval 3 which bump sites were kept is not checked.", text)
        self.assertNotIn("every bump site", text)

    def test_the_table_has_the_interval_column_only_for_interval_runs(self):
        report = self._report()
        self.assertEqual([r["interval"] for r in report["scan"]], [1, 1, 1])
        page = em_compare.build_html(report)
        self.assertIn("<th>Size (um)</th><th>Bump interval</th><th>Supply nodes tied for bumps</th>", page)
        self.assertIn("<tr><td>35</td><td>17.5</td><td>1</td><td>40</td>", page)
        self.assertIn("<td>bumps 35/17.5 interval 1</td>", page)
        self.assertIn("(bump interval 1)", " ".join(s for p in report["pairs"] for s in p["supply_answer"]["sentences"]))
        for run in (self.fine, self.mid, self.coarse):
            del run["bump_interval"], run["bump_sites"]
        report = self._report()
        self.assertNotIn("interval", report["scan"][0])
        self.assertNotIn("interval", em_compare.build_html(report))

    def test_different_intervals_drop_only_the_scan_table(self):
        for others, shown in (((1, 3, 1), "(1, 3)"), ((1, None, 1), "(1, none given)"), ((None, 3, None), "(none given, 3)")):
            for run, interval in zip((self.fine, self.mid, self.coarse), others):
                run.pop("bump_interval", None)
                if interval is not None:
                    run["bump_interval"] = interval
            report = self._report()
            note = f"No bump-pitch scan table: the bump runs have different bump intervals {shown}, which one table must not mix."
            self.assertEqual(report["scan_note"], note)
            self.assertNotIn("scan", report)
            self.assertNotIn("scan_sentences", report)
            self.assertEqual((len(report["pairs"]), len(report["summary"])), (3, 4))
            page = em_compare.build_html(report)
            self.assertIn(f"<h2>Bump-pitch scan</h2><p>{note}</p>", page)
            self.assertIn("All runs", page)
            self.assertNotIn("Bumps kept", page)

    def test_one_interval_or_one_bump_run_gives_no_note(self):
        self.assertNotIn("scan_note", self._report())
        self.assertIsNone(em_compare.scan_skip_note(self.ref, [self.ref, self.fine]))

    def test_load_run_checks_the_sites_of_interval_1_runs_only(self):
        for interval, expected in ((1, True), (3, None)):
            with tempfile.TemporaryDirectory() as tmp:
                meta = {"design": "t/d", "tag": "base", "net": "VDD", "supply": "bumps", "dbu": 2000, "bump_pitch_um": 40.0,
                        "bump_size_um": 20.0, "bump_interval": interval}
                for name, obj in (("ranking.json", {"design": {"total_current_a": 1.0, "n_unmatched_rows": 0, "power_source": {}},
                                                    "units": [], "checks": [], "assumptions": {"top_layer": "metal7"}, "grid_rows": {}}),
                                  ("meta.json", meta),
                                  ("geometry.json", {"die": [0, 0, 40, 40], "wires": [["metal7", 0, 19, 40, 21]], "vias": []})):
                    with open(os.path.join(tmp, name), "w") as f:
                        json.dump(obj, f)
                with open(os.path.join(tmp, "sources.txt"), "w") as f:
                    f.write("V0 Node_metal7_40000_40000 0 DC 1.100000\n")
                with open(os.path.join(tmp, "em.rpt"), "w") as f:
                    f.write("Node0 Layer,Node0 X location,Node0 Y location,Node1 Layer,Node1 X location,Node1 Y location,Current\n"
                            "metal7,20.0,20.0,metal6,20.0,20.0,1e-6\n")
                run = em_compare.load_run(tmp)
            self.assertEqual(run["bump_interval"], interval)
            self.assertEqual(run.get("bump_sites", {}).get("confirmed"), expected)


class TestSupplyFiles(unittest.TestCase):
    def test_load_run_reads_supply_ir_summary_sources_and_ranks(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, obj in (("ranking.json", {"design": {"total_current_a": 1.0, "n_unmatched_rows": 0, "power_source": {}},
                                                "units": [{"id": "w0", "kind": "wire", "layer": "metal1", "x": 0, "y": 0, "j_ma_cm2": 1.0, "rank": 1}],
                                                "checks": [], "assumptions": {"top_layer": "metal7"}, "grid_rows": {}}),
                              ("meta.json", {"design": "t/d", "tag": "base", "net": "VDD", "supply": "quad", "dbu": 2000}),
                              ("geometry.json", {"wires": [], "vias": []})):
                with open(os.path.join(tmp, name), "w") as f:
                    json.dump(obj, f)
            with open(os.path.join(tmp, "ir_report.txt"), "w") as f:
                f.write("Worstcase IR drop: 5.40e-02 V\nPercentage drop  : 4.91 %\nMaximum current    : 1.93e-03 A\n")
            with open(os.path.join(tmp, "sources.txt"), "w") as f:
                f.write("V0 Node_metal7_121000_96000 0 DC 1.100000\n")
            run = em_compare.load_run(tmp)
        self.assertEqual(run["supply"], "quad")
        self.assertEqual(run["ir_summary"]["drop_pct"], 4.91)
        self.assertEqual((run["sources"]["total"], run["sources"]["points_um"]), (1, [["metal7", 60.5, 48.0]]))
        self.assertEqual(run["units"]["w0"]["rank"], 1)


if __name__ == "__main__":
    unittest.main()
