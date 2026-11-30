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
from arch_sweep import _make_family_folds, _score  # noqa: E402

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
    keys = sorted(f[: -len("_thermal_labels.npz")] for f in os.listdir(DATA_DIR) if f.endswith("_thermal_labels.npz"))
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
            new, old = np.load(path), load_power(k)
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
    with open(ine.DEFAULT_OUT) as f:
        stored = {ine.run_key(r): r for r in json.load(f)["runs"]}
    train_ds, eval_ds = load_datasets("V1")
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
        train_ds, eval_ds = load_datasets(variant)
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
    with open(ine.DEFAULT_OUT) as f:
        runs = json.load(f)["runs"] + payload["runs"]
    with open(se.DEFAULT_OUT) as f:
        sym = json.load(f)
    keys, x, targets = se.load_track_arrays(TRACK, DATA_DIR)
    power = [load_power(k) for k in keys]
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
    se.write_summary(SUMMARY, lines)
    with open(REPORT, "w") as f:
        f.write(build_html(table, free_rows, q1, q2))
    print("\n".join(lines))


def _sentence(c, label):
    return (
        f"{c['label']}: {label(c['verdict'])}. Median change in error {c['median_delta']:+.4f} "
        f"(negative favours the first); first has lower error on {c['wins']} of {c['n']} designs and in "
        f"{c['families_negative']} of {c['n_families']} design families; adjusted p {c['adjusted_p']:.3g}."
    )


def build_html(table, free_rows, q1, q2):
    esc = html.escape
    parts = [
        "<!doctype html><html><head><meta charset='utf-8'><title>Power-map input</title><style>",
        ":root{color-scheme:light dark;--bg:#fff;--fg:#1a1a1a;--line:#ccc}",
        "@media(prefers-color-scheme:dark){:root{--bg:#161616;--fg:#e8e8e8;--line:#444}}",
        "body{background:var(--bg);color:var(--fg);font:16px/1.5 system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem}",
        ".t{overflow-x:auto}table{border-collapse:collapse}td,th{border:1px solid var(--line);padding:.25rem .6rem;text-align:right}",
        "th:first-child,td:first-child{text-align:left}li{margin:.5rem 0}</style></head><body>",
        "<h1>Does the power estimate help the thermal model?</h1>",
        "<p>The power estimate is cell area weighted by cell type. It is the same map HotSpot uses to make the "
        "temperature labels, so this measures how well each method uses HotSpot's input, not real chip heating. "
        "V1P and V2P are the models given the map; V1 and V2 are the same models without it.</p>",
        "<h2>Does adding the map help each network?</h2><ul>",
    ]
    parts += [f"<li>{esc(_sentence(c, q1_label))}</li>" for c in q1]
    parts.append("</ul><h2>With the map, do the networks beat simpler methods that also get it?</h2>")
    parts.append("<p>'Not shown to differ' means the test could not tell them apart, not that they are equal.</p>")
    parts.append(
        "<p><strong>Read these overall results with care.</strong> HotSpot solved 16 designs on a coarse grid "
        "and 14 on the full grid. A later check, not planned in advance, found that the blur has lower error on "
        "the 14 full-grid designs, while the networks given the map and blurs (V2P) have lower error on the 16 "
        "coarse-grid ones. The overall results mix these two. The blur's score also relies on building its map "
        "on the same grid HotSpot used. Details are in DESIGN_RUNS.md.</p><ul>"
    )
    parts += [f"<li>{esc(_sentence(c, q2_label))}</li>" for c in q2]
    parts.append("</ul><h2>Typical error (lower is better) and ranking agreement (higher is better)</h2><div class='t'><table>")
    parts.append("<tr><th>network</th><th>as produced</th><th>rescaled per design</th></tr>")
    for name, cells in table:
        parts.append(f"<tr><td>{esc(name)}</td>" + "".join(f"<td>{m:.4f} ({r:.2f})</td>" for m, r in cells) + "</tr>")
    parts.append("</table></div><h3>Simple methods</h3><div class='t'><table><tr><th>method</th><th>error (ranking)</th></tr>")
    parts += [f"<tr><td>{esc(n)}</td><td>{m:.4f} ({r:.2f})</td></tr>" for n, (m, r) in free_rows]
    parts.append(
        "</table></div><p>Error is the median over 30 designs of mean squared error on maps scaled 0 to 1; "
        "for networks, each design's error is first averaged over 5 training runs. "
        "pblur_sel is a blur of the power map with its width chosen on the training designs; "
        "+A also fits two numbers on the training designs. "
        "ridge_power is a linear model that also gets the map.</p></body></html>"
    )
    return "".join(parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["repro", "gate", "train", "analyze"], required=True)
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()
    payload = load_out(args.out)
    {"repro": stage_repro, "gate": stage_gate, "train": stage_train, "analyze": stage_analyze}[args.stage](args, payload)
    se.save_out(args.out, payload)


if __name__ == "__main__":
    main()
