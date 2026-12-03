import contextlib
import hashlib
import http.client
import io
import json
import os
import re
import sys
import tempfile
import threading
import time
import unittest
import urllib.parse
import urllib.request
from unittest import mock

import numpy as np

sys.dont_write_bytecode = True
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))

import research  # noqa: E402
import em_core  # noqa: E402

import torch  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

import compare_thermal_report  # noqa: E402
import symmetric_eval  # noqa: E402
from thermal_arch import build_thermal_model  # noqa: E402

DESIGN = "nangate45/gcd"
KEY = "nangate45_gcd_base"
OTHERS = ("nangate45_aes_base", "nangate45_ibex_base")
FORBIDDEN = (r"\bsafe", r"\bwinner", r"\bsignoff", r"\blifetime")


def write_design(data_dir, key, seed, labels=True):
    rng = np.random.default_rng(seed)
    maps = {n: rng.random((64, 64)).astype(np.float32)
            for n in ("cell_density", "macro_density", "pin_density", "fanout_density")}
    np.savez(os.path.join(data_dir, f"{key}_features.npz"), **maps)
    estimate = gaussian_filter(rng.random((64, 64)), 3).astype(np.float32)
    np.savez(os.path.join(data_dir, f"{key}_power_estimate.npz"), power_estimate=estimate)
    if labels:
        truth = compare_thermal_report.rescale(gaussian_filter(estimate, 4.0))
        np.savez(os.path.join(data_dir, f"{key}_thermal_labels.npz"), thermal_map=truth)
        np.savez(os.path.join(data_dir, f"{key}_irdrop_labels.npz"), irdrop_map=rng.random((64, 64)),
                 stripe_density=rng.random((64, 64)), via_density=rng.random((64, 64)))


def ranking(a2_status="not computed", limits=False, name=DESIGN):
    unit = {"x": 1.0, "y": 2.0, "j_ma_cm2": 0.5, "current_a": 0.001, "rank": 1}
    a2_passed = {"pass": True, "not computed": None}[a2_status]
    a2 = {"id": "A2", "title": "Balance", "passed": a2_passed, "detail": ""}
    if a2_passed is None:
        a2["status"] = "not computed"
    result = {
        "design": {"name": name, "tag": "base", "net": "VDD", "supply": "design", "activity_scale": 1.0},
        "checks": [{"id": "A1a", "title": "Vias matched", "passed": True, "detail": ""}, a2],
        "units": [{**unit, "id": "w1", "kind": "wire", "layer": "met1"},
                  {**unit, "id": "v1", "kind": "via", "layer": "via"}],
        "answers": ["Stored answer text."],
    }
    if limits:
        result["limits"] = {
            "temperature_c": 90.0, "library_temperature_c": 25.0,
            "via_basis": "per cut, assuming the cuts in an array share the current equally",
            "per_layer": [{"n_units": 4, "n_over": 0}],
            "top": [{"kind": "via", "layer": "via4", "usage": 0.5, "offset_match": False}],
            "derated": [{"t_c": 105, "lowest": 0.9, "highest": 2.4, "n_over": 5, "n_combinations": 6}],
            "per_array": {"n_over": 1, "max_usage": 1.12, "worst_id": "v33"},
            "not_compared": [{"layer": "met5", "kind": "wire", "reason": "no current along it", "supply_points": True}],
            "undefined": [],
        }
    return result


def part(page, title):
    return re.search(rf"<section><h2>{re.escape(title)}<.*?</section>", page, re.S).group(0)


def visible(markup):
    return re.sub(r"<details>.*?</details>", "", markup, flags=re.S)


def bullets(section):
    return re.findall(r"<li>(.*?)</li>", re.search(r"Read this with it</strong></p><ul>(.*?)</ul>", section).group(1))


def headline(section):
    return re.search(r"<p class='headline'><strong>(.*?)</strong></p>", section).group(1)


def digest(folder):
    out = {}
    for root, _, files in os.walk(folder):
        for name in files:
            path = os.path.join(root, name)
            with open(path, "rb") as f:
                out[os.path.relpath(path, folder)] = hashlib.sha256(f.read()).hexdigest()
    return out


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.data, self.experiments, self.checkpoints, self.results = (
            os.path.join(self.root, n) for n in ("data", "experiments", "checkpoints", "results"))
        for path in (self.data, self.experiments, self.checkpoints, self.results):
            os.makedirs(path)
        self.out = os.path.join(self.root, "page")

    def argv(self, command, design=DESIGN, extra=()):
        argv = [command, "--data-dir", self.data, "--experiments-dir", self.experiments,
                "--checkpoints-dir", self.checkpoints, "--results-dir", self.results]
        if design:
            argv += ["--design", design]
        return argv + list(extra)

    def run_cli(self, command, design=DESIGN, extra=()):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = research.main(self.argv(command, design, extra))
        return code, out.getvalue()

    def page(self):
        with open(os.path.join(self.out, "index.html")) as f:
            return f.read()

    def add_ranking(self, result, key=KEY):
        folder = os.path.join(self.experiments, "em", key)
        os.makedirs(folder)
        with open(os.path.join(folder, "ranking.json"), "w") as f:
            json.dump(result, f)

    def add_data(self, labels=True):
        write_design(self.data, KEY, 0, labels)
        for i, key in enumerate(OTHERS, 1):
            write_design(self.data, key, i)

    def add_default_model(self):
        torch.manual_seed(0)
        torch.save(build_thermal_model("unet", 5).state_dict(), os.path.join(self.checkpoints, "thermal_best.pt"))


class ThermalTests(Case):
    def sentences(self):
        code, text = self.run_cli("thermal")
        self.assertEqual(code, 0, text)
        return text

    def test_blur_sentence_when_blur_is_closer(self):
        self.add_data()
        self.add_default_model()
        text = self.sentences()
        self.assertIn("a plain blur of the power map is closer to HotSpot than the saved model (error ", text)
        self.assertNotIn("the saved model is closer", text)
        self.assertIn("HotSpot is fed the same power map as the blur", text)
        self.assertIn("lower error than the saved model on 3 of 3 designs", text)
        self.assertIn("because no usable training record was found", text)

    def test_blur_sentence_when_model_is_closer(self):
        self.add_data()
        self.add_default_model()
        preds = compare_thermal_report.predict_all(
            os.path.join(self.checkpoints, "thermal_best.pt"), self.data, torch.device("cpu"))[0]
        for key, pred in preds.items():
            np.savez(os.path.join(self.data, f"{key}_thermal_labels.npz"),
                     thermal_map=compare_thermal_report.rescale(pred))
        text = self.sentences()
        self.assertIn("the saved model is closer to HotSpot than a plain blur of the power map (error ", text)
        self.assertNotIn("blur of the power map is closer", text)
        self.assertIn("the saved model has no training record).", text)
        self.assertIn("lower error than the saved model on 0 of 3 designs", text)

    def captions(self):
        self.assertEqual(self.run_cli("demo", extra=["--out-dir", self.out])[0], 0)
        return " ".join(re.findall(r"<figcaption>(.*?)</figcaption>", self.page()))

    def add_power_model(self, train, test):
        os.makedirs(os.path.join(self.checkpoints, "power"))
        path = os.path.join(self.checkpoints, "power", "thermal_best.pt")
        torch.save(build_thermal_model("unet", 26, base_features=4).state_dict(), path)
        with open(path, "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        with open(path + ".json", "w") as f:
            json.dump({"pt_sha256": sha, "arch": "unet", "arch_kwargs": {"base_features": 4}, "in_channels": 26,
                       "inputs": "power", "train_keys": train, "val_keys": [], "test_keys": test}, f)
        medians = {"net": 0.008, "blur": 0.007}
        with open(os.path.join(self.experiments, "family_holdout.json"), "w") as f:
            json.dump({"analysis": {"decision": "DO NOT make it the default", "per_family": {"gcd": [5, medians]},
                                    "table": {"All designs": [30, medians, {}]}}}, f)

    def test_power_model_trained_on_this_design_is_captioned_as_no_test(self):
        self.add_data()
        self.add_default_model()
        self.add_power_model([KEY, *OTHERS], [])
        self.assertIn("(trained on this design, so not a test): error", self.captions())
        self.assertIn("used to choose the blur width, so", self.sentences())

    def test_power_model_group_and_family_test(self):
        self.add_data()
        self.add_default_model()
        self.add_power_model(list(OTHERS), [KEY])
        text = self.sentences()
        self.assertIn("status: shown", text)
        self.assertIn("(this design was not used to train it or to choose a version): error", self.captions())
        self.assertNotIn("used to choose the blur width, so", text)
        self.assertIn("did not pass the rule", visible(part(self.page(), research.THERMAL_TITLE)))
        self.assertIn("did not pass the rule", text)
        self.assertIn("8.0 for the network and 7.0 for the blur", text)

    def test_thermal_caveats_stay_visible(self):
        self.add_data()
        self.add_default_model()
        self.add_power_model([KEY, *OTHERS], [])
        self.captions()
        shown = visible(part(self.page(), research.THERMAL_TITLE))
        self.assertLessEqual(len(bullets(shown)), 4)
        for caveat in ("is fed the same power map", "not degrees", "has no training record",
                       "used to choose the blur width, so", "trained on this design, so not a test.",
                       "family left out each time", "8.0 for the network and 7.0 for the blur", "did not pass the rule"):
            self.assertIn(caveat, " ".join(bullets(shown)), caveat)
        self.assertIn("is closer to HotSpot", headline(shown))
        self.assertIn(f"<strong>{research.THERMAL_TITLE}:</strong> {headline(shown)}</li>", self.page())

    def test_missing_label_is_a_clean_message(self):
        self.add_data(labels=False)
        self.add_default_model()
        text = self.sentences()
        self.assertIn("status: partial", text)
        self.assertIn("no HotSpot heat reference", text)
        self.assertFalse(os.path.exists(self.out))

        def fake(command, timeout):
            self.assertTrue(command[1].endswith("predict_thermal.py"))
            np.savez(command[command.index("--out") + 1], thermal_pred_norm=np.eye(64))

        with mock.patch.object(research, "run_tool", side_effect=fake):
            code, printed = self.run_cli("demo", extra=["--out-dir", self.out])
        self.assertEqual(code, 0, printed)
        self.assertIn("(not scored)", self.page())

    def test_a_broken_design_is_reported_in_the_section(self):
        self.add_data()
        self.add_default_model()
        np.savez(os.path.join(self.data, f"{OTHERS[0]}_thermal_labels.npz"), wrong=np.zeros(1))
        code, text = self.run_cli("thermal")
        self.assertEqual(code, 2)
        self.assertIn("the heat comparison could not be run: KeyError", text)


class IRDropTests(Case):
    def store_scores(self, verdict="Indistinguishable", drop=None, blur_error=None, constant=0.04):
        """Blur width and score come from the real baseline code, so the page has to reproduce them."""
        keys, x, targets = symmetric_eval.load_track_arrays("irdrop", self.data)
        scores, sigmas = symmetric_eval.baseline_results(
            "irdrop", x, targets, keys, symmetric_eval._make_family_folds(keys))
        blur = scores["blur_sel|P1"]
        if blur_error is not None:
            blur[KEY]["heldout_mse"] = blur_error
        runs = [{"track": "irdrop", "arch": arch, "fold": "gcd", "frac": 1.0,
                 "designs": {KEY: {"P1": {"heldout_mse": mse}, "P0": {"heldout_mse": raw}}}}
                for arch, mse, raw in (("unet32", 0.3, 0.021), ("unet32", 0.5, 0.023), ("fno", 0.01, 0.033))]
        versus_constant = [{"label": f"{a} {pp} vs const_mean", "verdict": "Indistinguishable", "verdict_rank_waived": waived,
                     "wins": wins, "n": 30}
                    for pp, waived, wins in (("P1", "Worse", 5), ("P0", "Indistinguishable", 14))
                    for a in ("unet32", "fno")]
        stored = {
            "runs": runs,
            "baselines": {"irdrop": {"blur_sel|P1": blur, "const_mean|P0": {KEY: {"heldout_mse": constant}}}},
            "baseline_sigmas": {"irdrop": sigmas},
            "analysis": {
                "S2": {"irdrop": {"main": [{"label": f"{a} P1 vs blur_sel|P1", "verdict": verdict, "n": 30}
                                           for a in ("unet32", "fno")]}},
                "S3": {"comparisons": versus_constant},
            },
        }
        if drop:
            del stored[drop]
        with open(os.path.join(self.experiments, "symmetric_eval.json"), "w") as f:
            json.dump(stored, f)
        with open(os.path.join(self.experiments, "symmetric_eval_report.html"), "w") as f:
            f.write("Context: per-design rescaling (P1) raises the median error of both networks. "
                    "The P1 comparisons therefore say little about the unscaled models.")
        return blur[KEY]["heldout_mse"], sigmas["blur_sel|P1"]["gcd"]

    def irdrop_page(self):
        self.assertEqual(self.run_cli("demo", extra=["--out-dir", self.out])[0], 0)
        return visible(part(self.page(), research.IRDROP_TITLE))

    def test_irdrop_caveats_stay_visible(self):
        self.add_data()
        self.store_scores()
        shown = self.irdrop_page()
        self.assertLessEqual(len(bullets(shown)), 4)
        text = " ".join(bullets(shown))
        for caveat in ("No model clearly beats a blur, and none is shown to beat a constant guess.",
                       "but not the constant guess, and on this design stretching raised the error of 1 of 2",
                       "say little about the unscaled models", "not a measurement of a real chip", "not volts",
                       "No trained IR-drop model on this machine, so no model prediction is shown.",
                       "not from a model file on this machine"):
            self.assertIn(caveat, text, caveat)
        self.assertIn("constant guess error 40.0", headline(shown))

    def test_irdrop_headline_follows_the_scores(self):
        # Stored fixture: U-Net 400 and FNO 10 stretched; 22 and 33 unstretched.
        self.add_data()
        cases = (
            (0.001, "a constant guess (the same value everywhere) is closer to PDNSim than either network, with or "
                    "without stretching"),
            (1.0, "both networks are closer to PDNSim than a constant guess, with or without stretching"),
            (0.04, "only the Fourier neural operator is closer to PDNSim than a constant guess when the network maps "
                   "are stretched as in the test, but both networks are closer to PDNSim than a constant guess without"),
        )
        for constant, finding in cases:
            self.store_scores(constant=constant)
            self.assertIn(f"In the stored scores for this design, {finding}", headline(self.irdrop_page()), constant)

    def test_pictured_blur_reproduces_the_stored_score(self):
        self.add_data()
        score, width = self.store_scores()
        section = research.irdrop_section(research.parse_args(self.argv("irdrop")), "nangate45", "gcd")
        caption = (f"Simple comparison method, not a model: blur of where the cells are (width {width:g}, "
                   "as scored below)")
        self.assertIn(caption, section["images"])
        self.assertIn(f"gives {score * 1000:.1f}, the same as in the table", " ".join(section["sentences"]))
        with np.load(os.path.join(self.data, f"{KEY}_features.npz")) as f:
            cells = f["cell_density"]
        with np.load(os.path.join(self.data, f"{KEY}_irdrop_labels.npz")) as t:
            truth = research.minmax(t["irdrop_map"].astype(np.float32))
        pictured = research.minmax(gaussian_filter(cells, width))
        self.assertAlmostEqual(float(np.mean((pictured - truth) ** 2)), score, places=6)
        self.assertEqual(section["images"][caption], research.png(pictured))

    def test_a_blur_score_that_cannot_be_reproduced_is_said(self):
        self.add_data()
        self.store_scores(blur_error=0.9)
        text = self.run_cli("irdrop")[1]
        self.assertIn("stored score differ", text)
        self.assertIn("the table holds 900.0", text)
        self.assertNotIn("the same as in the table", text)

    def test_missing_model_message_and_both_score_columns(self):
        self.add_data()
        self.store_scores()
        code, text = self.run_cli("irdrop")
        self.assertEqual(code, 0)
        self.assertIn("No trained IR-drop model on this machine", text)
        self.assertRegex(text, r"U-Net \(.*\), average of 2 training runs \| 400\.0 \| 22\.0")
        self.assertRegex(text, r"Fourier .* \| 10\.0 \| 33\.0")
        self.assertIn("stretching raised the error of 1 of 2", text)
        self.assertIn("say little about the unscaled models", text)
        self.assertIn("the Fourier neural operator 10.0, ", text)
        self.assertIn("No model clearly beats a blur, and none is shown to beat a constant guess.", text)
        self.assertIn("With the network maps stretched but the constant guess not, as the test compared them, the two network types had lower error than the constant guess on only 5 and 5 "
                      "of 30 designs", text)
        self.assertIn("finds both networks worse than the constant guess", text)
        self.assertIn("Without stretching, the two network types had lower error than the constant "
                      "guess on 14 and 14 of 30 designs", text)

    def test_overall_sentence_follows_the_stored_verdicts(self):
        self.add_data()
        self.store_scores(verdict="Better")
        text = self.run_cli("irdrop")[1]
        self.assertNotIn("No model clearly beats", text)
        self.assertIn("2 of 2 network types were clearly better than a blur", text)

    def test_missing_field_is_named_and_leaves_no_table(self):
        self.add_data()
        self.store_scores(drop="baselines")
        text = self.run_cli("irdrop")[1]
        self.assertIn("status: partial", text)
        self.assertIn("'baselines'", text)
        self.assertNotIn("Error score as compared", text)


class EMTests(Case):
    def test_not_computed_is_never_a_pass(self):
        self.add_ranking(ranking())
        code, _ = self.run_cli("demo", extra=["--out-dir", self.out])
        self.assertEqual(code, 0)
        row = re.search(r"<tr><td>Via currents between each pair[^<]*</td><td>([^<]*)</td>", self.page())
        self.assertEqual(row.group(1), "not computed")

    def em_page(self, result, design=DESIGN):
        platform, name = design.split("/")
        self.add_ranking(result, f"{platform}_{name}_base")
        self.assertEqual(self.run_cli("demo", design, ["--out-dir", self.out])[0], 0)
        return visible(part(self.page(), research.EM_TITLE))

    def test_limit_conditions_stay_visible(self):
        os.makedirs(os.path.join(self.experiments, "em"))
        with open(os.path.join(self.experiments, "em", "overview.html"), "w") as f:
            f.write("")
        shown = self.em_page(ranking("not computed", limits=True, name="sky130hd/gcd"), "sky130hd/gcd")
        self.assertLessEqual(len(bullets(shown)), 4)
        for text in ("0 of 4 compared", "default switching activity and vias read per cut",
                     "but at 105 °C (an estimate), or if the via limit is meant per via group, some can be over",
                     "not every layer was compared", "balance check: not computed",
                     "not a manufacturing approval check"):
            self.assertIn(text, headline(shown))
        for text in ("only compares pieces within this design", "not a manufacturing approval check",
                     "limits are for 90 °C only", "cell library at 25 °C", "at 105 °C the highest use",
                     "an estimate, not part of the technology file", "compared per cut",
                     "in a real group the edge holes carry more", "meant per via group, the number of vias",
                     "Not compared: met5 wires", "links from the grid into the cells", "alternating current",
                     "Switching activity is assumed", "carries 50% of its limit",
                     "current would need to rise 2 times", "(balance check): not computed."):
            self.assertIn(text, " ".join(bullets(shown)), text)
        self.assertNotIn("overview.html", self.page())
        self.assertNotIn("v33", self.page())

    def test_limit_headline_follows_the_counts(self):
        result = ranking("pass", limits=True)
        result["limits"]["per_layer"] = [{"n_units": 4, "n_over": 3}]
        shown = headline(self.em_page(result))
        self.assertIn("3 of 4 compared wires and vias are over", shown)
        self.assertIn(", and also at 105", shown)
        self.assertIn("balance check: pass", shown)

    def test_headline_without_limits_follows_the_ranking(self):
        result = ranking("pass")
        result["units"][1].update(layer="via9", j_ma_cm2=7.5)
        shown = self.em_page(result)
        self.assertIn("0.5 on wires (met1) and 7.5 on vias (via9)", headline(shown))
        self.assertIn("within this design only; no current limit is applied)", headline(shown))
        self.assertNotIn("balance check", " ".join(bullets(shown)))

    def test_uncomputed_balance_check_stays_visible_without_limits(self):
        shown = self.em_page(ranking("not computed"))
        self.assertIn("balance check: not computed", headline(shown))
        self.assertIn("(balance check): not computed.", " ".join(bullets(shown)))
        self.assertIn("not a manufacturing approval check", " ".join(bullets(shown)))

    def test_limit_box_does_not_pass_an_uncomputed_balance_check(self):
        self.add_ranking(ranking("not computed", limits=True))
        text = self.run_cli("em")[1]
        self.assertIn("(balance check): not computed.", text)
        self.assertNotIn("(balance check): pass", text)

    def test_nothing_over_leaves_out_the_other_readings_sentence(self):
        result = ranking("pass", limits=True)
        result["limits"]["derated"][0]["n_over"] = 0
        result["limits"]["per_array"]["n_over"] = 0
        self.add_ranking(result)
        self.assertNotRegex(self.run_cli("em")[1], r"some (are|can be) over")

    def test_only_the_as_designed_run_of_this_design_is_accepted(self):
        changes = ({"net": "VSS"}, {"supply": "quad"}, {"activity_scale": 2.0}, {"name": "nangate45/aes"},
                   {"tag": "other"})
        self.add_ranking(ranking())
        path = os.path.join(self.experiments, "em", KEY, "ranking.json")
        for change in changes:
            result = ranking()
            result["design"].update(change)
            with open(path, "w") as f:
                json.dump(result, f)
            code, text = self.run_cli("em")
            self.assertEqual(code, 2, change)
            self.assertIn("not the as-designed run", text)
            self.assertNotIn("most stressed", text)

    def test_failed_extraction_kills_only_its_own_container(self):
        write_design(self.data, KEY, 0)
        target = os.path.join(self.out, "em_base")
        calls = []

        def docker(command, **kwargs):
            calls.append(command[1:])
            output = {"ps": "other\nours\n", "inspect": target if command[-1] == "ours" else "/elsewhere",
                      "kill": ""}[command[1]]
            return mock.Mock(stdout=output)

        with mock.patch.object(research.shutil, "which", return_value="docker"), \
                mock.patch.object(research, "run_tool", side_effect=[None, "no result after 3900 seconds"]), \
                mock.patch.object(research.subprocess, "run", side_effect=docker):
            code, text = self.run_cli("demo", extra=["--out-dir", self.out, "--run-docker"])
        self.assertEqual(code, 0, text)
        self.assertEqual([c for c in calls if c[0] == "kill"], [["kill", "ours"]])
        self.assertIn("no result after 3900 seconds", self.page())

    def test_a_timeout_kills_the_grandchildren_too(self):
        code = "import subprocess, sys; subprocess.run([sys.executable, '-c', 'import time; time.sleep(60)'])"
        start = time.monotonic()
        problem = research.run_tool([sys.executable, "-c", code], 1)
        self.assertEqual(problem, "no result after 1 seconds")
        self.assertLess(time.monotonic() - start, 20)
        self.assertGreater(research.EXTRACT_TIMEOUT_S, 3600)

    def test_missing_limit_field_is_named(self):
        result = ranking("pass", limits=True)
        del result["limits"]["derated"]
        self.add_ranking(result)
        code, text = self.run_cli("em")
        self.assertEqual(code, 2)
        self.assertIn("'derated'", text)

    def test_unsupported_platform(self):
        code, text = self.run_cli("em", "asap7/gcd")
        self.assertEqual(code, 2)
        self.assertIn("platform not supported", text)

    def test_extracted_but_not_ranked_prints_the_command(self):
        folder = os.path.join(self.experiments, "em", KEY)
        os.makedirs(folder)
        open(os.path.join(folder, "em.rpt"), "w").close()
        with mock.patch.object(research.subprocess, "Popen") as popen:
            code, text = self.run_cli("em")
        popen.assert_not_called()
        self.assertEqual(code, 0)
        self.assertIn(f"em_ranking.py --dir {folder}", text)
        self.add_data()
        self.assertEqual(self.run_cli("demo", extra=["--out-dir", self.out])[0], 0)
        self.assertIn(f"em_ranking.py --dir {folder}", visible(part(self.page(), research.EM_TITLE)))

    def test_no_docker_is_a_clean_message(self):
        with mock.patch.object(research.shutil, "which", return_value=None):
            code, text = self.run_cli("demo", extra=["--out-dir", self.out, "--run-docker"])
        self.assertEqual(code, 2)
        self.assertFalse(os.path.exists(self.out))
        self.add_data()
        with mock.patch.object(research.shutil, "which", return_value=None):
            code, text = self.run_cli("demo", extra=["--out-dir", self.out, "--run-docker"])
        self.assertEqual(code, 0, text)
        self.assertIn("Docker is not installed", self.page())

    def test_docker_run_writes_under_the_output_folder(self):
        write_design(self.data, KEY, 0)
        commands = []

        def fake(command, timeout):
            commands.append(command)
            if command[1].endswith("em_ranking.py"):
                folder = command[-1]
                os.makedirs(folder)
                with open(os.path.join(folder, "ranking.json"), "w") as f:
                    json.dump(ranking(), f)

        with mock.patch.object(research.shutil, "which", return_value="docker"), \
                mock.patch.object(research, "run_tool", side_effect=fake):
            code, text = self.run_cli("demo", extra=["--out-dir", self.out, "--run-docker"])
        self.assertEqual(code, 0, text)
        self.assertEqual(commands[0][1:3], ["image", "inspect"])
        self.assertEqual(commands[1][2:], ["--design", DESIGN, "--out-dir", os.path.join(self.out, "em_base")])
        self.assertEqual(commands[2][2:], ["--dir", os.path.join(self.out, "em_base")])
        self.assertIn("most stressed", self.page())


class DemoTests(Case):
    def test_page_is_self_contained_and_inputs_are_untouched(self):
        self.add_data()
        self.add_default_model()
        self.add_ranking(ranking("pass", limits=True))
        before = [digest(p) for p in (self.data, self.experiments, self.checkpoints, self.results)]
        code, text = self.run_cli("demo", extra=["--out-dir", self.out])
        self.assertEqual(code, 0, text)
        self.assertEqual([digest(p) for p in (self.data, self.experiments, self.checkpoints, self.results)], before)
        self.assertEqual(sorted(os.listdir(self.out)), [research.MARKER, "index.html"])
        page = self.page()
        self.assertNotRegex(page, r"(src|href)=['\"]https?:")
        for pattern in FORBIDDEN:
            self.assertIsNone(re.search(pattern, page, re.IGNORECASE), pattern)
        self.assertEqual(self.run_cli("demo", extra=["--out-dir", self.out])[0], 0)

    def test_nothing_available_exits_2_without_a_page(self):
        code, text = self.run_cli("demo", "nangate45/nosuch", ["--out-dir", self.out])
        self.assertEqual(code, 2)
        self.assertIn("nangate45_nosuch_base_features.npz", text)
        self.assertFalse(os.path.exists(self.out))

    def test_bad_design_exits_2(self):
        for design in ("gcd", "../x", "a/b/c"):
            with self.assertRaises(SystemExit) as raised:
                self.run_cli("demo", design, ["--out-dir", self.out])
            self.assertEqual(raised.exception.code, 2)

    def test_existing_folder_without_marker_is_refused(self):
        self.add_ranking(ranking())
        os.makedirs(self.out)
        with self.assertRaises(SystemExit):
            self.run_cli("demo", extra=["--out-dir", self.out])
        self.assertEqual(os.listdir(self.out), [])

    def test_out_dir_inside_data_is_refused(self):
        self.add_ranking(ranking())
        target = os.path.join(em_core.CONGESTION_DIR, "data", "research_test_refused")
        with self.assertRaises(SystemExit):
            self.run_cli("demo", extra=["--out-dir", target])
        self.assertFalse(os.path.exists(target))

    def test_list(self):
        write_design(self.data, KEY, 0)
        self.add_ranking(ranking(), "sky130hd_gcd_base")
        with mock.patch.object(research.shutil, "which", return_value=None):
            code, text = self.run_cli("list", None)
        self.assertEqual(code, 0)
        rows = {line.split()[0]: line.split()[1:] for line in text.splitlines() if "/gcd " in line}
        self.assertEqual(rows[DESIGN], ["yes", "yes", "yes", "yes", "-", "-"])
        self.assertEqual(rows["sky130hd/gcd"], ["-", "-", "-", "-", "yes", "-"])
        self.assertIn("checkpoint irdrop_best.pt: missing", text)
        self.assertIn("docker installed: no", text)


class ServeTests(Case):
    def start(self):
        server = research.make_server(self.experiments, 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 10)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server

    def status(self, server, path, method="GET"):
        connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
        try:
            connection.request(method, path)
            response = connection.getresponse()
            return response.status, response.read()
        finally:
            connection.close()

    def put(self, path, text="x"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)

    def test_binds_the_loopback_address_only(self):
        self.assertEqual(self.start().server_address[0], "127.0.0.1")

    def test_nothing_outside_the_experiments_folder_is_served(self):
        secret = os.path.join(self.root, "secret.txt")
        self.put(secret, "SECRET")
        self.put(os.path.join(self.root, "experiments-other", "a.txt"), "SECRET")
        self.put(os.path.join(self.experiments, "ok.html"), "fine")
        os.symlink(secret, os.path.join(self.experiments, "link.txt"))
        os.symlink(self.root, os.path.join(self.experiments, "linkdir"))
        os.makedirs(os.path.join(self.experiments, "folder"))
        os.symlink(secret, os.path.join(self.experiments, "folder", "index.html"))
        server = self.start()
        self.assertEqual(self.status(server, "/ok.html"), (200, b"fine"))
        for path in ("/../secret.txt", "/%2e%2e/secret.txt", "/..%2fsecret.txt", "/folder/../../secret.txt",
                     "/" + secret, "/%2F" + secret.lstrip("/"), "/../experiments-other/a.txt", "/link.txt",
                     "/linkdir/secret.txt", "/folder/", "/folder", "/", "/%00", "/missing"):
            code, body = self.status(server, path)
            self.assertEqual(code, 404, path)
            self.assertNotIn(b"SECRET", body, path)

    def test_only_get_is_answered(self):
        self.put(os.path.join(self.experiments, "ok.html"))
        server = self.start()
        for method in ("HEAD", "POST", "PUT", "DELETE"):
            self.assertEqual(self.status(server, "/ok.html", method)[0], 501, method)
        self.assertEqual(os.listdir(self.experiments), ["ok.html"])

    def test_every_link_on_the_page_is_served(self):
        self.add_data()
        self.add_ranking(ranking("pass"))
        em = os.path.join(self.experiments, "em")
        for name in (f"{KEY}/report.html", f"{KEY}_act2/report.html", f"{KEY}_bumps35s17.5/report.html",
                     "compare_gcd_supply/compare.html", "overview.html"):
            self.put(os.path.join(em, name))
        self.put(os.path.join(em, "compare_gcd_supply", "compare.json"), json.dumps({"reference": f"em/{KEY}"}))
        code, printed = self.run_cli("demo")
        self.assertEqual(code, 0, printed)
        command = f"python3 util/ml/congestion/research.py serve --design {DESIGN}"
        self.assertIn(f"If a link does not open, run `{command}` and use the address it prints.", printed)
        server = self.start()
        url = f"http://127.0.0.1:{server.server_address[1]}/demo/nangate45_gcd/index.html"
        with urllib.request.urlopen(url, timeout=10) as response:
            page = response.read().decode()
        self.assertIn(f"<code>{command}</code>", visible(page))
        links = re.findall(r"href='([^']*)'", page)
        self.assertEqual(len(links), 5)
        for link in links:
            with urllib.request.urlopen(urllib.parse.urljoin(url, link), timeout=10) as response:
                self.assertEqual(response.status, 200, link)
        for about in re.findall(r"</a>(.*?)</li>", page):
            self.assertRegex(about, r"^: \w.+\.$")

    def serve(self, extra=()):
        with mock.patch.object(research.http.server.ThreadingHTTPServer, "serve_forever",
                               side_effect=KeyboardInterrupt):
            return self.run_cli("serve", extra=extra)

    def test_serve_prints_the_page_address_and_builds_nothing(self):
        code, text = self.serve(["--port", "0"])
        self.assertEqual(code, 2)
        self.assertIn("Run first: python3 util/ml/congestion/research.py demo --design nangate45/gcd", text)
        self.assertEqual(os.listdir(self.experiments), [])
        self.put(os.path.join(self.experiments, "demo", "nangate45_gcd", "index.html"))
        code, text = self.serve(["--port", "0"])
        self.assertEqual(code, 0, text)
        self.assertRegex(text, r"Open http://127\.0\.0\.1:\d+/demo/nangate45_gcd/index\.html")

    def test_a_taken_default_port_gives_a_free_one(self):
        self.put(os.path.join(self.experiments, "demo", "nangate45_gcd", "index.html"))
        taken = self.start().server_address[1]
        with mock.patch.object(research, "DEFAULT_PORT", taken):
            code, text = self.serve()
        self.assertEqual(code, 0, text)
        self.assertNotIn(f":{taken}/", text)
        self.assertIn("http://127.0.0.1:", text)


class TestReviewFixes(unittest.TestCase):
    def test_the_pin_link_check_does_not_claim_the_grid_to_cell_links(self):
        self.assertIn("does not cover the links from the grid down to the cells", research.CHECK_NAMES["A1b"])
        self.assertTrue(research.CHECK_NAMES["A1b"].startswith("Short links inside cell pins"))


if __name__ == "__main__":
    unittest.main()
