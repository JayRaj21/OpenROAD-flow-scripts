"""
Leave-one-circuit-family-out test of the power-input U-Net, trained the way
train_thermal.py trains it. Design and decision rule: DESIGN_RUNS.md,
"Leave-one-circuit-family-out test ... pre-registration".

Usage (from flow/), in order:
  python3 util/ml/congestion/training/family_holdout_eval.py --stage gate
  python3 util/ml/congestion/training/family_holdout_eval.py --stage train
  python3 util/ml/congestion/training/family_holdout_eval.py --stage analyze
"""

import argparse
import html
import json
import os
import sys
import time

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from torch.utils.data import DataLoader, Subset

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "..", "models"))
sys.path.insert(0, os.path.join(_HERE, "..", "loop"))

import symmetric_eval as se  # noqa: E402
from arch_sweep import UPSAMPLED_KEYS_CORRECTED, _make_family_folds, _score  # noqa: E402
from thermal_arch import DEFAULT_ARCH_KWARGS, build_thermal_model, thermal_heatmap  # noqa: E402
from thermal_dataset import split_thermal_dataset  # noqa: E402
from thermal_inputs import PowerThermalDataset, in_channels, load_power_estimate, power_path  # noqa: E402
from train_thermal import fit  # noqa: E402

_CONGESTION = os.path.abspath(os.path.join(_HERE, ".."))
DATA_DIR = os.path.join(_CONGESTION, "data")
_EXP = os.path.join(_CONGESTION, "experiments")
OUT = os.path.join(_EXP, "family_holdout.json")
SUMMARY = os.path.join(_EXP, "family_holdout_summary.md")
REPORT = os.path.join(_EXP, "family_holdout_report.html")
SHIPPED = os.path.join(_CONGESTION, "checkpoints", "power", "thermal_best.pt")
READINESS = os.path.join(_EXP, "readiness_sweep.json")

SEEDS = (0, 1, 2, 3, 4)
EPOCHS, BATCH, LR = 200, 8, 1e-3
BLUR_WIDTHS = (1.0, 2.0, 4.0, 8.0, 12.0, 16.0)
MARGIN = 1.25


def split_indices(dataset, held_out):
    """train_thermal's own 70/15/15 split of every design not held out.
    Returns dataset indices (train, val)."""
    kept = [i for i, k in enumerate(dataset.keys) if k not in held_out]
    subset = Subset(dataset, kept)
    train, val, _unused = split_thermal_dataset(subset)
    return [kept[i] for i in train.indices], [kept[i] for i in val.indices]


def train_one(data_dir, held_out, seed, device, epochs=EPOCHS):
    """Same order of operations as train_thermal.train(): seed, dataset,
    split, loaders, model, fit. Returns (model with best weights, info)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    dataset = PowerThermalDataset(data_dir, augment=True)
    train_idx, val_idx = split_indices(dataset, held_out)
    loaders = [
        DataLoader(Subset(dataset, idx), batch_size=BATCH, shuffle=shuffle, num_workers=2, pin_memory=True)
        for idx, shuffle in ((train_idx, True), (val_idx, False))
    ]
    model = build_thermal_model("unet", in_channels=in_channels("power"), **DEFAULT_ARCH_KWARGS["unet"]).to(device)
    result = fit(
        model, loaders[0], loaders[1], epochs=epochs, lr=LR, laplacian_weight=0.0, device=device,
        log=lambda *_: None,
    )
    model.load_state_dict(result["best_state"])
    model.eval()
    info = {
        "train_keys": sorted(dataset.keys[i] for i in train_idx),
        "val_keys": sorted(dataset.keys[i] for i in val_idx),
        "best_epoch": result["best_epoch"],
    }
    return model, info


def score_designs(model, data_dir, keys, device):
    ds = PowerThermalDataset(data_dir, augment=False)
    out = {}
    with torch.no_grad():
        for i, key in enumerate(ds.keys):
            if key not in keys:
                continue
            item = ds[i]
            pred = thermal_heatmap(model, item["x"].unsqueeze(0).to(device))[0, 0].cpu().numpy()
            truth = item["thermal"][0].numpy()
            out[key] = {"P0": _score(pred, truth), "P1": _score(se.p1(pred), truth)}
    return out


def load_out(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {"runs": [], "gate": None}


def stage_gate(args, payload, device):
    start = time.time()
    model, info = train_one(args.data_dir, set(), 0, device)
    shipped = torch.load(args.shipped, map_location="cpu")
    mine = {k: v.cpu() for k, v in model.state_dict().items()}
    same = mine.keys() == shipped.keys() and all(torch.equal(mine[k], shipped[k]) for k in mine)
    payload["gate"] = {"pass": bool(same), "best_epoch": info["best_epoch"], "wall_s": time.time() - start}
    print(payload["gate"])


def stage_train(args, payload, device):
    if not (payload["gate"] or {}).get("pass"):
        raise SystemExit("G-repro has not passed")
    keys = list(PowerThermalDataset(args.data_dir).keys)
    done = {(r["fold"], r["seed"]) for r in payload["runs"]}
    n = 0
    for seed in SEEDS:
        for fold in _make_family_folds(keys):
            if (fold["name"], seed) in done:
                continue
            held = set(fold["held_out"])
            start = time.time()
            model, info = train_one(args.data_dir, held, seed, device)
            assert not held & set(info["train_keys"] + info["val_keys"]), "held-out design leaked"
            payload["runs"].append(
                {"fold": fold["name"], "seed": seed, "wall_s": time.time() - start, **info,
                 "designs": score_designs(model, args.data_dir, held, device)}
            )
            se.save_out(args.out, payload)
            n += 1
            if n % 9 == 0:
                print(f"{n} new runs (seed {seed} done)", flush=True)
    print(f"done: {n} new runs")


# ---------------------------------------------------------------- analysis


def series_from_runs(runs, pp):
    out = {}
    for r in sorted(runs, key=lambda r: r["seed"]):
        for key, v in r["designs"].items():
            e = out.setdefault(key, {"mse": [], "rho": [], "mae": [], "top10": []})
            e["mse"].append(v[pp]["heldout_mse"])
            e["rho"].append(v[pp]["spatial_spearman"])
            e["mae"].append(v[pp]["heldout_mae"])
            e["top10"].append(v[pp]["top10_abs_err"])
    return out


def baselines(runs, keys, x, targets, power):
    """blur and linear, each fitted per family on exactly the designs the
    network used (its train + validation lists)."""
    index = {k: i for i, k in enumerate(keys)}
    blurred = {w: np.stack([se.p1(gaussian_filter(p, w)) for p in power]) for w in BLUR_WIDTHS}
    feats = [
        np.concatenate(
            [se.ridge_design_features(xi, se.RIDGE_CHANNELS["thermal"], True),
             se.ridge_design_features(p[None], (0,), True)], axis=1)
        for xi, p in zip(x, power)
    ]
    out = {"blur": {}, "linear": {}}
    widths = {}
    for r in (r for r in runs if r["seed"] == SEEDS[0]):
        fit_idx = [index[k] for k in r["train_keys"] + r["val_keys"]]
        held = [index[k] for k in r["designs"]]
        assert not set(fit_idx) & set(held)
        w = min(BLUR_WIDTHS, key=lambda w: np.mean((blurred[w][fit_idx] - targets[fit_idx]) ** 2))
        widths[r["fold"]] = w
        y = np.concatenate([targets[i].astype(np.float64).ravel() for i in fit_idx])
        model = se.dt.ridge_fit(np.concatenate([feats[i] for i in fit_idx]), y, se.RIDGE_ALPHA)
        for i in held:
            out["blur"][keys[i]] = _score(blurred[w][i], targets[i])
            pred = se.dt.ridge_predict(model, feats[i]).reshape(targets[i].shape)
            out["linear"][keys[i]] = _score(se.p1(pred), targets[i])
    return out, widths


def decide(verdicts, group_medians):
    """verdicts: {comparator: verdict}; group_medians: {group: (net, blur)}."""
    r1 = all(verdicts[c] == "Better" for c in ("blur", "linear"))
    r2 = all(net <= MARGIN * blur for net, blur in group_medians.values())
    return r1, r2, r1 and r2


def stage_analyze(args, payload):
    runs = payload["runs"]
    keys, x, targets = se.load_track_arrays("thermal", args.data_dir)
    power = [load_power_estimate(power_path(os.path.join(args.data_dir, f"{k}_features.npz"))) for k in keys]
    net = series_from_runs(runs, "P1")
    raw_out = series_from_runs(runs, "P0")
    if len(net) != len(keys) or any(len(e["mse"]) != len(SEEDS) for e in net.values()):
        raise SystemExit("Incomplete runs: need every design with all seeds")
    free, widths = baselines(runs, keys, x, targets, power)
    free_series = {n: se.free_series({"thermal": free}, "thermal", n) for n in free}
    values = {"net": se.per_design(net, "mse"), **{n: se.per_design(s, "mse") for n, s in free_series.items()}}

    lines = []
    emit = lines.append
    emit(f"G-repro: {'PASS' if payload['gate']['pass'] else 'FAIL'}; blur width per family: {widths}")
    comps = se.run_comparisons(
        [(f"network vs {n}", net, free_series[n]) for n in ("blur", "linear")],
        se.families_of(keys), len(SEEDS), emit,
    )
    verdicts = {n: c["verdict"] for n, c in zip(("blur", "linear"), comps)}
    groups = {
        "HotSpot full grid": [k for k in keys if k not in UPSAMPLED_KEYS_CORRECTED],
        "HotSpot coarse grid (small chips)": [k for k in keys if k in UPSAMPLED_KEYS_CORRECTED],
        "All designs": list(keys),
        "All except asap7_gcd": [k for k in keys if k != "asap7_gcd_base"],
    }
    table = {
        g: (len(ks), {m: float(np.median([v[k] for k in ks])) for m, v in values.items()},
            {n: sum(values["net"][k] < values[n][k] for k in ks) for n in free})
        for g, ks in groups.items()
    }
    gm = {g: (table[g][1]["net"], table[g][1]["blur"]) for g in list(groups)[:2]}
    r1, r2, ready = decide(verdicts, gm)
    decision = "MAKE IT THE DEFAULT CANDIDATE" if ready else "DO NOT make it the default"

    for g, (n, med, wins) in table.items():
        emit(f"{g} (n={n}): " + "  ".join(f"{m}={v * 1000:.2f}" for m, v in med.items())
             + f"  network lower than blur {wins['blur']}/{n}, than linear {wins['linear']}/{n}")
    emit(f"network unscaled, all designs: {np.median(list(se.per_design(raw_out, 'mse').values())) * 1000:.2f}")
    families = {}
    for k in keys:
        families.setdefault(se.families_of([k])[k], []).append(k)
    per_family = {
        f: (len(ks), {m: float(np.median([v[k] for k in ks])) for m, v in values.items()})
        for f, ks in sorted(families.items())
    }
    for f, (n, med) in per_family.items():
        emit(f"family {f} (n={n}): " + "  ".join(f"{m}={v * 1000:.2f}" for m, v in med.items()))
    seed_medians = [
        float(np.median([e["mse"][i] for e in net.values()])) * 1000 for i in range(len(SEEDS))
    ]
    emit("network median by seed: " + ", ".join(f"{v:.2f}" for v in seed_medians))
    raw_unet = None
    if args.readiness and os.path.exists(args.readiness):
        with open(args.readiness) as f:
            old = [r for r in json.load(f)["runs"] if r["arch"] == "unet32" and r["protocol"] == "lofo"]
        per = {}
        for r in old:
            per.setdefault(r["design"], []).append(r["heldout_mse"])
        if len(per) == len(keys):
            raw_unet = float(np.median([np.mean(v) for v in per.values()]))
            emit(f"stored raw U-Net family holdout (100 epochs, unscaled): {raw_unet * 1000:.2f}")
    emit(f"R1={r1}  R2={r2}  DECISION: {decision}")

    payload["analysis"] = {"verdicts": verdicts, "comparisons": comps, "table": table, "per_family": per_family,
                           "r1": r1, "r2": r2, "decision": decision, "seed_medians": seed_medians}
    se.write_summary(args.summary, lines)
    with open(args.report, "w") as f:
        f.write(build_html(table, per_family, comps, r1, r2, ready, lines))
    print("\n".join(lines))


LABELS = (("net", "New U-Net with power map"), ("blur", "Blur of the power map (no neural network)"),
          ("linear", "Linear model given the power map"))


def build_html(table, per_family, comps, r1, r2, ready, lines):
    esc = html.escape
    n_all, med, wins = table["All designs"]
    top = max(med.values())
    bars = "".join(
        f"<div class='row'><div>{esc(label)}</div><div><div class='bar {m}' style='width:{100 * med[m] / top:.1f}%'></div></div>"
        f"<div class='num'>{med[m] * 1000:.1f}</div></div>"
        for m, label in LABELS
    )

    def rows(items):
        body = ""
        for name, n, values in items:
            best = min(values, key=values.get)
            body += f"<tr><td>{esc(name)} ({n})</td>" + "".join(
                f"<td class='{'best' if m == best else ''}'>{values[m] * 1000:.1f}{' (lowest)' if m == best else ''}</td>"
                for m, _ in LABELS
            ) + "</tr>"
        head = "".join(f"<th>{esc(label)}</th>" for _, label in LABELS)
        return f"<div class='t'><table><tr><th>Designs</th>{head}</tr>{body}</table></div>"

    answer = (
        "Yes, it passes the rule set in advance." if ready else "No. It does not pass the rule set in advance."
    )
    first = (
        "It was clearly better than both the blur and the linear model."
        if r1 else "It was not shown to be clearly better than both the blur and the linear model."
    )
    second = (
        "In both HotSpot groups it stayed close enough to the blur."
        if r2 else "In at least one HotSpot group its error was more than 1.25 times the blur's."
    )
    return "".join(
        [
            "<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'>",
            "<title>Family-by-family test</title><style>",
            ":root{color-scheme:light dark;--bg:#fcfcfb;--card:#fff;--fg:#0b0b0b;--mut:#52514e;--line:#e0dfda;--net:#eb6834;--blur:#1baf7a;--linear:#2a78d6}",
            "@media(prefers-color-scheme:dark){:root{--bg:#1a1a19;--card:#242321;--fg:#fff;--mut:#c3c2b7;--line:#3a3933;--net:#d95926;--blur:#199e70;--linear:#3987e5}}",
            "body{background:var(--bg);color:var(--fg);font:17px/1.6 system-ui,sans-serif;max-width:56rem;margin:0 auto;padding:1.5rem 1rem 3rem}",
            ".card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:.8rem 1.1rem}.mut{color:var(--mut)}",
            ".row{display:grid;grid-template-columns:minmax(0,18rem) minmax(0,1fr) 3.5rem;gap:.75rem;align-items:center;margin:.5rem 0}",
            ".bar{height:1.1rem;border-radius:0 4px 4px 0;min-width:2px}.bar.net{background:var(--net)}.bar.blur{background:var(--blur)}.bar.linear{background:var(--linear)}",
            ".num{text-align:right;font-weight:600}.t{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:.93rem}",
            "td,th{border-bottom:1px solid var(--line);padding:.45rem .6rem;text-align:right}td:first-child,th:first-child{text-align:left}.best{font-weight:700}",
            "pre{white-space:pre-wrap;font-size:.8rem}summary{cursor:pointer;font-weight:600;margin-top:2rem}",
            "@media(max-width:34rem){.row{grid-template-columns:minmax(0,1fr) 3.5rem}.row>div:first-child{grid-column:1/-1}}</style></head><body>",
            "<h1>Should the new U-Net become the default?</h1>",
            f"<div class='card'><p><strong>{esc(answer)}</strong></p><p>{esc(first)} {esc(second)}</p></div>",
            "<p>Each circuit family (for example, every version of the JPEG circuit) was removed in turn. The model was "
            "retrained 5 times without it, then tested on it. So no test design had a related design in training.</p>",
            f"<h2>Typical error on all {n_all} designs</h2><p><strong>Shorter bar = more accurate.</strong></p>{bars}",
            f"<p class='mut'>The U-Net had lower error than the blur on {wins['blur']} of {n_all} designs and lower than "
            f"the linear model on {wins['linear']} of {n_all}.</p>",
            "<h2>By how HotSpot ran</h2>", rows([(g, n, m) for g, (n, m, _) in table.items()]),
            "<h2>By circuit family</h2>", rows([(f, n, m) for f, (n, m) in per_family.items()]),
            "<h2>How to read this</h2><ul><li>Error score: average squared difference from HotSpot, times 1,000, for the "
            "middle (median) design. Every prediction is rescaled to 0 to 1 per design first.</li>",
            "<li>HotSpot was given the same power map, so this measures how well each method reproduces HotSpot, not "
            "how hot a real chip gets.</li><li>The model's settings were chosen after earlier results on these designs, "
            "so this is not a test on fresh data. Some families contain only one design.</li></ul>",
            f"<details><summary>Full statistics (for technical readers)</summary><pre>{esc(chr(10).join(lines))}</pre></details>",
            "</body></html>",
        ]
    )


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["gate", "train", "analyze"], required=True)
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--summary", default=SUMMARY)
    ap.add_argument("--report", default=REPORT)
    ap.add_argument("--shipped", default=SHIPPED, help="Checkpoint the gate must reproduce")
    ap.add_argument("--readiness", default=READINESS, help="Stored raw U-Net runs; '' skips that line")
    return ap.parse_args(argv)


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = load_out(args.out)
    if args.stage == "gate":
        stage_gate(args, payload, device)
    elif args.stage == "train":
        stage_train(args, payload, device)
    else:
        stage_analyze(args, payload)
    se.save_out(args.out, payload)


if __name__ == "__main__":
    main()
