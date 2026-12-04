"""
Does the placement-based power estimate help the thermal networks?

`power_grid` (stored beside each thermal label) is HotSpot's input. It is
built from instance areas and cell types alone, so it is available at
inference; stage `repro` proves that from the placed databases. See the
"Power-estimate input experiment" entries in DESIGN_RUNS.md.

Variants: V1P = V1 + min-max power map; V2P = V2 + min-max power map and its
min-max blurs. V1/V2 are the stored runs of input_norm_eval.py.

Usage (from flow/), in order:
  python3 util/ml/congestion/training/power_input_eval.py --stage repro
  python3 util/ml/congestion/training/power_input_eval.py --stage gate
  python3 util/ml/congestion/training/power_input_eval.py --stage train
  python3 util/ml/congestion/training/power_input_eval.py --stage analyze
"""

import argparse
import html
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import input_norm_eval as ine  # noqa: E402
import symmetric_eval as se  # noqa: E402
from arch_sweep import UPSAMPLED_KEYS_CORRECTED, _make_family_folds, _score  # noqa: E402

_CONGESTION = os.path.abspath(os.path.join(_HERE, ".."))
_FLOW = os.path.abspath(os.path.join(_CONGESTION, "..", "..", ".."))
_EXP = os.path.join(_CONGESTION, "experiments")
DATA_DIR = os.path.join(_CONGESTION, "data")
DEFAULT_OUT = os.path.join(_EXP, "power_input_eval.json")
SUMMARY = os.path.join(_EXP, "power_input_eval_summary.md")
REPORT = os.path.join(_EXP, "power_input_eval_report.html")

TRACK = "thermal"
BASE_OF = {"V1P": "V1", "V2P": "V2"}
POWER_BLURS = (1.0, 2.0, 4.0, 8.0)
SWEEP_SIGMAS = (1.0, 2.0, 4.0, 8.0, 12.0, 16.0)
IMAGE = "openroad/orfs-ml:latest"


def load_power(key: str, data_dir: str = DATA_DIR) -> np.ndarray:
    """Reads ONLY `power_grid`; the temperature target is never touched here."""
    with np.load(os.path.join(data_dir, f"{key}_thermal_labels.npz")) as d:
        return d["power_grid"].astype(np.float32)


def power_channels(power: np.ndarray, variant: str) -> np.ndarray:
    maps = [power]
    if variant == "V2P":
        maps += [gaussian_filter(power, s) for s in POWER_BLURS]
    return ine.minmax_channels(np.stack(maps).astype(np.float32))


def in_channels(variant: str) -> int:
    return ine.in_channels(TRACK, BASE_OF[variant]) + (1 if variant == "V1P" else 1 + len(POWER_BLURS))


def load_datasets(variant: str, data_dir: str = DATA_DIR):
    """(train, eval) datasets for a variant. V1/V2 are passed through unchanged."""
    base = BASE_OF.get(variant, variant)
    train_ds, eval_ds = ine.load_datasets(TRACK, base, data_dir)
    if variant in BASE_OF:
        # Both wrappers hold their own item list, built before any flip.
        for ds in (train_ds, eval_ds):
            for key, item in zip(ds.keys, ds.items):
                extra = torch.from_numpy(power_channels(load_power(key, data_dir), variant))
                item["x"] = torch.cat([item["x"], extra], dim=0)
    return train_ds, eval_ds


def run_one(arch, variant, fold, seed, train_ds, eval_ds, device):
    n = in_channels(variant) if variant in BASE_OF else ine.in_channels(TRACK, variant)
    epochs = se.EPOCHS[TRACK]
    with ine.channels_override(TRACK, n):
        preds, wall_s = se.train_and_predict(
            arch, TRACK, train_ds, eval_ds, list(fold["held_out"]), seed, epochs, se.BATCH_SIZE, se.LR, device
        )
    rec = se.neural_run_record(TRACK, arch, fold["name"], seed, 1.0, epochs, preds, wall_s)
    rec["variant"] = variant
    return rec


def load_out(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {"runs": [], "gate_runs": [], "gates": {}}


# ---------------------------------------------------------------- gates

_REPRO_DRIVER = """
import sys
import numpy as np
import odb
from scipy.ndimage import zoom
sys.path.insert(0, "/code")
import extract_thermal_labels as ex

for line in open("/work/designs.txt"):
    key, rel = line.split()
    db = odb.dbDatabase.create()
    odb.read_db(db, "/results/" + rel)
    block = db.getChip().getBlock()
    die = block.getDieArea()
    dbu = block.getDbUnitsPerMicron()
    w = ex._dbu_to_m(die.xMax() - die.xMin(), dbu)
    h = ex._dbu_to_m(die.yMax() - die.yMin(), dbu)
    total = ex.POWER_DENSITY_W_PER_MM2 * w * h * 1e6
    hs = ex._adaptive_hotspot_grid(w, h, 64)
    grid, _ = ex.build_power_grid(block, hs, total)
    grid = grid.astype(np.float32)
    if hs < 64:
        grid = zoom(grid, 64 / hs, order=1)
    np.save("/work/" + key + ".npy", grid)
    print("REPRO", key)
"""


def odb_for(key: str) -> str:
    platform, rest = key.split("_", 1)
    design, tag = rest.rsplit("_", 1)
    return f"{platform}/{design}/{tag}/3_place.odb"


def stage_repro(args, payload):
    keys = sorted(f[: -len("_thermal_labels.npz")] for f in os.listdir(args.data_dir) if f.endswith("_thermal_labels.npz"))
    with tempfile.TemporaryDirectory() as work:
        os.chmod(work, 0o777)
        with open(os.path.join(work, "designs.txt"), "w") as f:
            f.writelines(f"{k} {odb_for(k)}\n" for k in keys)
        with open(os.path.join(work, "driver.py"), "w") as f:
            f.write(_REPRO_DRIVER)
        cmd = [
            "docker", "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}",
            "-v", f"{os.path.join(_FLOW, 'results')}:/results:ro",
            "-v", f"{os.path.join(_CONGESTION, 'data_collection')}:/code:ro",
            "-v", f"{work}:/work", "-e", "PYTHONDONTWRITEBYTECODE=1", IMAGE, "bash", "-c",
            "B=$(command -v openroad || echo /OpenROAD-flow-scripts/tools/install/OpenROAD/bin/openroad); "
            "$B -no_init -python -exit /work/driver.py",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        errors = {}
        for k in keys:
            path = os.path.join(work, f"{k}.npy")
            if not os.path.exists(path):
                errors[k] = None
                continue
            new, old = np.load(path), load_power(k, args.data_dir)
            same_shape = new.shape == old.shape
            errors[k] = float(np.max(np.abs(new - old)) / np.max(np.abs(old))) if same_shape else None
    bad = {k: e for k, e in errors.items() if e is None or e > 1e-5}
    payload["gates"]["G-repro"] = {"pass": not bad and len(errors) == 30, "checked": len(errors), "bad": bad,
                                   "max_rel_err": max((e for e in errors.values() if e is not None), default=None)}
    print(json.dumps(payload["gates"]["G-repro"])[:900])
    if bad:
        print(res.stdout[-1500:], res.stderr[-1500:])


def stage_gate(args, payload):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(args.base_runs) as f:
        stored = {ine.run_key(r): r for r in json.load(f)["runs"]}
    train_ds, eval_ds = load_datasets("V1", args.data_dir)
    folds = [f for f in _make_family_folds(eval_ds.keys) if f["name"] in ine.GATE_FOLDS]
    matched = checked = 0
    for seed in ine.GATE_SEEDS:
        for arch in se.NEURAL:
            for fold in folds:
                rec = run_one(arch, "V1", fold, seed, train_ds, eval_ds, device)
                old = stored[ine.run_key(rec)]
                for d, v in rec["designs"].items():
                    checked += 1
                    matched += repr(v["P0"]["heldout_mse_torch"]) == repr(old["designs"][d]["P0"]["heldout_mse_torch"])
    payload["gates"]["G-V1"] = {"pass": checked == 36 and matched == checked, "matched": matched, "checked": checked}
    print(payload["gates"]["G-V1"])


def stage_train(args, payload):
    failed = [g for g in ("G-repro", "G-V1") if not payload["gates"].get(g, {}).get("pass")]
    if failed:
        raise SystemExit(f"Gates not passed: {failed}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    done = {ine.run_key(r) for r in payload["runs"]}
    n_new = 0
    for variant in BASE_OF:
        train_ds, eval_ds = load_datasets(variant, args.data_dir)
        folds = _make_family_folds(eval_ds.keys)
        for seed in ine.SEEDS:
            for arch in se.NEURAL:
                for fold in folds:
                    if (TRACK, arch, variant, fold["name"], seed) in done:
                        continue
                    rec = run_one(arch, variant, fold, seed, train_ds, eval_ds, device)
                    payload["runs"] = ine.merge_runs(payload["runs"], [rec])
                    se.save_out(args.out, payload)
                    n_new += 1
                    if n_new % 20 == 0:
                        print(f"{n_new} new runs ({variant}, seed {seed})", flush=True)
    print(f"done: {n_new} new runs")


# ---------------------------------------------------------------- baselines


def power_baselines(x, power, targets, keys, folds):
    """{predictor|pp: {design: score}}; everything fitted on training designs."""
    out: dict[str, dict] = {}
    sigmas: dict[str, dict] = {}
    maps = {s: np.stack([se._max_norm(gaussian_filter(p, s)) for p in power]) for s in SWEEP_SIGMAS}
    feats = [
        np.concatenate(
            [
                se.ridge_design_features(xi, se.RIDGE_CHANNELS[TRACK], True),
                se.ridge_design_features(p[None], (0,), True),
            ],
            axis=1,
        )
        for xi, p in zip(x, power)
    ]
    for fold in folds:
        train_idx, test_idx = se.dt.fold_indices(keys, fold)
        for pp in ("P1", "P1+A"):
            s = se.select_sigma(maps, targets, train_idx, pp)
            sigmas.setdefault(f"pblur_sel|{pp}", {})[fold["name"]] = s
            chosen = se.variant_maps(maps[s], targets, train_idx)[pp]
            for i in test_idx:
                out.setdefault(f"pblur_sel|{pp}", {})[keys[i]] = _score(chosen[i], targets[i])
        y = np.concatenate([targets[i].astype(np.float64).ravel() for i in train_idx])
        model = se.dt.ridge_fit(np.concatenate([feats[i] for i in train_idx]), y, se.RIDGE_ALPHA)
        for i in test_idx:
            pred = se.dt.ridge_predict(model, feats[i]).reshape(targets[i].shape)
            out.setdefault("ridge_power|P0", {})[keys[i]] = _score(pred, targets[i])
            out.setdefault("ridge_power|P1", {})[keys[i]] = _score(se.p1(pred), targets[i])
    return out, sigmas


# ---------------------------------------------------------------- analysis

Q2_FREE = ("pblur_sel|P1", "ridge_power|P1")


def q1_label(verdict):
    return {"Better": "helps", "Worse": "hurts"}.get(verdict, "no demonstrated effect")


def q2_label(verdict):
    return {"Better": "network better", "Worse": "network worse"}.get(verdict, "not shown to differ")


def stage_analyze(args, payload):
    with open(args.base_runs) as f:
        runs = json.load(f)["runs"] + payload["runs"]
    keys, x, targets = se.load_track_arrays(TRACK, args.data_dir)
    power = [load_power(k, args.data_dir) for k in keys]
    free, sigmas = power_baselines(x, power, targets, keys, _make_family_folds(keys))
    families = se.families_of(keys)

    def net(arch, variant, pp):
        return ine.series_for(runs, TRACK, arch, variant, pp)

    def base(name):
        return se.free_series({TRACK: free}, TRACK, name)

    lines: list[str] = []

    def emit(s=""):
        lines.append(s)

    emit("## Gates")
    for k, v in payload["gates"].items():
        emit(f"{k}: {'PASS' if v['pass'] else 'FAIL'} (checked {v['checked']})")

    table = []
    for arch in se.NEURAL:
        for variant in ("V1", "V1P", "V2", "V2P"):
            cells = [(se.median_of(net(arch, variant, pp), "mse"), se.median_of(net(arch, variant, pp), "rho")) for pp in ("P0", "P1")]
            table.append((f"{arch} {variant}", cells))
    free_rows = [(name, (se.median_of(base(name), "mse"), se.median_of(base(name), "rho"))) for name in free]
    if args.symmetric:
        with open(args.symmetric) as f:
            sym = json.load(f)
        old_ridge = se.free_series(sym["baselines"], TRACK, "ridge_mm|P1")
        free_rows.append(("ridge_mm|P1 (no power map)", (se.median_of(old_ridge, "mse"), se.median_of(old_ridge, "rho"))))
    emit("## Median MSE (median Spearman): P0 | P1")
    for name, cells in table:
        emit(f"{name}: " + " | ".join(f"{m:.5f} ({r:.3f})" for m, r in cells))
    for name, (m, r) in free_rows:
        emit(f"{name}: {m:.5f} ({r:.3f})")
    emit(f"pblur sigma chosen per fold: {sigmas}")

    emit("## Q1: power map vs none, P0 (Holm m=4)")
    specs = [(f"{a} {v} vs {BASE_OF[v]}", net(a, v, "P0"), net(a, BASE_OF[v], "P0")) for a in se.NEURAL for v in BASE_OF]
    q1 = se.run_comparisons(specs, families, len(ine.SEEDS), emit)
    emit("## Q2: power-fed networks vs free/linear predictors with the same map, P1 (Holm m=8)")
    specs = [(f"{a} {v} vs {b}", net(a, v, "P1"), base(b)) for a in se.NEURAL for v in BASE_OF for b in Q2_FREE]
    q2 = se.run_comparisons(specs, families, len(ine.SEEDS), emit)

    payload["baselines"], payload["analysis"] = free, {"q1": q1, "q2": q2}
    se.write_summary(args.summary, lines)
    with open(args.report, "w") as f:
        per_design = {}
        for _, key, is_net in CHART_ROWS:
            series = net(*key.split(), "P1") if is_net else base(key)
            per_design[key] = se.per_design(series, "mse")
        f.write(build_html(table, free_rows, q1, q2, grid_split(per_design, UPSAMPLED_KEYS_CORRECTED)))
    print("\n".join(lines))


def _sentence(c, label):
    return (
        f"{c['label']}: {label(c['verdict'])}. Median change in error {c['median_delta']:+.4f} "
        f"(negative favours the first); first has lower error on {c['wins']} of {c['n']} designs and in "
        f"{c['families_negative']} of {c['n_families']} design families; adjusted p {c['adjusted_p']:.3g}."
    )


# Plain names for the main chart: (label, results key, is a neural network).
CHART_ROWS = [
    ("U-Net, not given the power map", "unet32 V2", True),
    ("U-Net, given the power map", "unet32 V2P", True),
    ("FNO, not given the power map", "fno V2", True),
    ("FNO, given the power map", "fno V2P", True),
    ("Blur of the power map (no neural network)", "pblur_sel|P1", False),
    ("Linear model given the power map", "ridge_power|P1", False),
]
PLAIN_ARCH = {"unet32": "U-Net", "fno": "FNO"}


def grid_split(per_design, coarse_keys):
    """{row key: {design: error}} -> [(group description, n, {row key: median})]."""
    keys = sorted(next(iter(per_design.values())))
    groups = [
        ("HotSpot ran at full detail", [k for k in keys if k not in coarse_keys]),
        ("HotSpot ran on a coarse grid for a small chip", [k for k in keys if k in coarse_keys]),
    ]
    return [
        (name, len(g), {row: float(np.median([v[k] for k in g])) for row, v in per_design.items()})
        for name, g in groups
        if g
    ]


def _help_answer(q1):
    counts = " and ".join(
        f"the {PLAIN_ARCH[c['label'].split()[0]]} on {c['wins']} of {c['n']} chip designs"
        for c in q1
        if " V2P " in c["label"]
    )
    if all(c["verdict"] == "Better" for c in q1):
        return "Yes.", f"Both networks became more accurate: {counts}."
    return "Not clearly.", f"Designs that improved: {counts}."


def _blur_answer(q2):
    versus_blur = [c for c in q2 if c["label"].endswith("pblur_sel|P1")]
    given = [c for c in versus_blur if " V2P " in c["label"]]
    sharp = [c for c in versus_blur if " V1P " in c["label"]]
    head = "At least one does." if any(c["verdict"] == "Better" for c in given) else "Not shown overall."
    if all(c["verdict"] == "Indistinguishable" for c in given):
        text = (
            "When the networks also got blurred copies of their inputs, the test could not tell them "
            "apart from the blur. That does not prove they are equally good."
        )
    else:
        text = "Results differ by network; see the statistics at the bottom."
    if sharp and all(c["verdict"] == "Worse" for c in sharp):
        text += " Without those blurred copies, both networks did worse than the blur."
    return head, text


def build_html(table, free_rows, q1, q2, split):
    esc = html.escape
    rescaled = {name: cells[1][0] for name, cells in table}
    rescaled.update({name: m for name, (m, _) in free_rows})
    top = max(rescaled[key] for _, key, _ in CHART_ROWS)
    bars = "".join(
        f"<div class='row'><div class='name'>{esc(label)}</div>"
        f"<div><div class='bar {'net' if is_net else 'simple'}' style='width:{100 * rescaled[key] / top:.1f}%'></div></div>"
        f"<div class='num'>{rescaled[key] * 1000:.1f}</div></div>"
        for label, key, is_net in CHART_ROWS
    )

    labels = {key: label for label, key, _ in CHART_ROWS}
    best = [min(meds, key=meds.get) for _, _, meds in split]
    split_head = "".join(f"<th>{esc(name)}<br>({n} designs)</th>" for name, n, _ in split)
    split_body = "".join(
        f"<tr><td>{esc(label)}</td>"
        + "".join(
            f"<td class='best'>{meds[key] * 1000:.1f} (lowest)</td>" if best[i] == key else f"<td>{meds[key] * 1000:.1f}</td>"
            for i, (_, _, meds) in enumerate(split)
        )
        + "</tr>"
        for label, key, _ in CHART_ROWS
    )
    split_answer = " ".join(
        f"Where {name} ({n} designs), the lowest error came from: {labels[best[i]]}."
        for i, (name, n, _) in enumerate(split)
    )
    help_head, help_text = _help_answer(q1)
    blur_head, blur_text = _blur_answer(q2)

    full = "".join(
        f"<tr><td>{esc(name)}</td>" + "".join(f"<td>{m:.4f} ({r:.2f})</td>" for m, r in cells) + "</tr>"
        for name, cells in table
    )
    simple = "".join(f"<tr><td>{esc(n)}</td><td>{m:.4f} ({r:.2f})</td></tr>" for n, (m, r) in free_rows)
    stats_list = "".join(f"<li>{esc(_sentence(c, q1_label))}</li>" for c in q1)
    stats_list += "".join(f"<li>{esc(_sentence(c, q2_label))}</li>" for c in q2)

    return "".join(
        [
            "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
            "<meta name='viewport' content='width=device-width, initial-scale=1'>",
            "<title>Power map results</title><style>",
            ":root{color-scheme:light dark;--bg:#fcfcfb;--card:#fff;--fg:#0b0b0b;--mut:#52514e;--line:#e0dfda;--net:#2a78d6;--simple:#eb6834}",
            "@media(prefers-color-scheme:dark){:root{--bg:#1a1a19;--card:#242321;--fg:#fff;--mut:#c3c2b7;--line:#3a3933;--net:#3987e5;--simple:#d95926}}",
            "body{background:var(--bg);color:var(--fg);font:18px/1.6 system-ui,sans-serif;max-width:52rem;margin:0 auto;padding:1.5rem 1rem 3rem}",
            "h1{font-size:1.7rem;line-height:1.25}h2{font-size:1.25rem;margin-top:2.5rem}",
            ".card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:.9rem 1.1rem;margin:.8rem 0}",
            ".card h3{margin:0 0 .25rem;font-size:1.05rem}.card p{margin:.25rem 0}.mut{color:var(--mut)}",
            ".row{display:grid;grid-template-columns:minmax(0,17rem) minmax(0,1fr) 3.5rem;gap:.75rem;align-items:center;margin:.55rem 0}",
            ".name{font-size:.95rem;line-height:1.35}.bar{height:1.1rem;border-radius:0 4px 4px 0;min-width:2px}",
            ".bar.net{background:var(--net)}.bar.simple{background:var(--simple)}.num{text-align:right;font-variant-numeric:tabular-nums;font-weight:600}",
            ".key{display:inline-block;width:.8rem;height:.8rem;border-radius:2px;margin:0 .35rem 0 1rem}.key:first-child{margin-left:0}",
            ".t{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:.95rem}td,th{border-bottom:1px solid var(--line);padding:.5rem .6rem;text-align:right;vertical-align:top}",
            "th:first-child,td:first-child{text-align:left}.best{font-weight:700}",
            "details{margin-top:2.5rem}summary{cursor:pointer;font-weight:600}details li{font-size:.9rem;margin:.4rem 0}",
            "@media(max-width:34rem){.row{grid-template-columns:minmax(0,1fr) 3.5rem}.name{grid-column:1/-1}}",
            "</style></head><body>",
            "<h1>Does giving the thermal model a power estimate help?</h1>",
            "<p>The model predicts where a chip will run hot. The <strong>power map</strong> is a rough estimate "
            "of where power is used, worked out from the size and type of each cell in the layout.</p>",
            "<h2>Short answers</h2>",
            f"<div class='card'><h3>Does the power map help? {esc(help_head)}</h3><p>{esc(help_text)}</p></div>",
            f"<div class='card'><h3>Do the networks beat a simple blur of the map? {esc(blur_head)}</h3><p>{esc(blur_text)}</p></div>",
            f"<div class='card'><h3>Is that the whole story? No.</h3><p>{esc(split_answer)}</p>"
            "<p class='mut'>This split was noticed after the results were in, so treat it as something to test next.</p></div>",
            "<h2>Prediction error, all 30 designs</h2><p><strong>Shorter bar = more accurate.</strong></p>",
            "<p class='mut'><span class='key' style='background:var(--net)'></span>Neural network"
            "<span class='key' style='background:var(--simple)'></span>Simpler method</p>",
            bars,
            "<p class='mut'>Error score: each map is scaled from 0 to 1; the score is the average squared "
            "difference from HotSpot, times 1,000, for the middle (median) design. All predictions are rescaled "
            "to 0 to 1 in the same way. Network scores are averaged over 5 training runs. Every network shown "
            "also got blurred copies of its inputs.</p>",
            "<h2>The same score, split by how HotSpot ran</h2>",
            f"<div class='t'><table><tr><th>Method</th>{split_head}</tr>{split_body}</table></div>",
            "<h2>What these results cannot tell you</h2><ul>",
            "<li>How hot a real chip gets. The comparison is with the HotSpot simulator, and HotSpot was fed "
            "this same power map.</li>",
            "<li>Temperatures in degrees. Only the pattern of hotter and cooler areas is predicted.</li>",
            "<li>How the blur would score if its map were not built on the same grid HotSpot used. An early check "
            "suggests worse; see DESIGN_RUNS.md.</li></ul>",
            "<details><summary>Full statistics (for technical readers)</summary>",
            "<p>The tests of whether the map helps compare outputs as produced. The tests against simpler methods "
            "compare rescaled outputs. Errors here are not multiplied by 1,000; ranking agreement (Spearman) is "
            "in brackets. V1P and V2P were given the map; V2 and V2P also got blurred inputs.</p>",
            f"<div class='t'><table><tr><th>Network</th><th>As produced</th><th>Rescaled</th></tr>{full}</table></div>",
            f"<div class='t'><table><tr><th>Simpler method</th><th>Error (ranking)</th></tr>{simple}</table></div>",
            f"<ul>{stats_list}</ul></details></body></html>",
        ]
    )


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["repro", "gate", "train", "analyze"], required=True)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--base-runs", default=ine.DEFAULT_OUT, help="input_norm_eval runs holding V1/V2")
    ap.add_argument("--symmetric", default=se.DEFAULT_OUT, help="Source of the ridge_mm row; '' drops it")
    ap.add_argument("--summary", default=SUMMARY)
    ap.add_argument("--report", default=REPORT)
    return ap.parse_args(argv)


def main():
    args = parse_args()
    payload = load_out(args.out)
    {"repro": stage_repro, "gate": stage_gate, "train": stage_train, "analyze": stage_analyze}[args.stage](args, payload)
    se.save_out(args.out, payload)


if __name__ == "__main__":
    main()
