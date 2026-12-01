"""
Side-by-side thermal report: HotSpot, a model without the power estimate, a
model with it, and a plain blur of the estimate.

Every prediction is rescaled to 0..1 per design before scoring, so no method
gets that step while another does. Designs are grouped by how the new model
used them, read from its sidecar; only the "never used" group is a test.

Usage (from flow/):
  python3 util/ml/congestion/inference/compare_thermal_report.py \\
      --out util/ml/congestion/experiments/thermal_compare_report.html
"""

import argparse
import base64
import html
import io
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.ndimage import gaussian_filter

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "models"))
sys.path.insert(0, os.path.join(_HERE, "..", "training"))

from thermal_arch import load_thermal_model, thermal_heatmap  # noqa: E402
from thermal_dataset import ThermalDataset  # noqa: E402
from thermal_inputs import PowerThermalDataset, load_power_estimate, power_path  # noqa: E402

BLUR_WIDTHS = (1.0, 2.0, 4.0, 8.0, 12.0, 16.0)
METHODS = (
    ("old", "Your saved model (no power map)"),
    ("new", "New model with power map"),
    ("blur", "Blur of the power map (no neural network)"),
)
GROUPS = (
    ("test", "Never used to build the new model"),
    ("val", "Used to choose which version of the new model to keep"),
    ("train", "Used to train the new model"),
)


def rescale(m: np.ndarray) -> np.ndarray:
    span = float(m.max() - m.min())
    return (m - m.min()) / span if span > 0 else np.full_like(m, 0.5)


def error(pred: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean((pred.astype(np.float64) - truth.astype(np.float64)) ** 2))


def choose_blur(estimates: dict, truths: dict, train_keys) -> float:
    """Blur width with the lowest mean error on the training designs only."""
    scores = {
        w: np.mean([error(rescale(gaussian_filter(estimates[k], w)), truths[k]) for k in train_keys])
        for w in BLUR_WIDTHS
    }
    return min(scores, key=scores.get)


def circuit(key: str) -> str:
    """'<platform>_<circuit>_<tag>' -> circuit name, with the _lvt variant merged."""
    return key.split("_", 1)[1].rsplit("_", 1)[0].removesuffix("_lvt")


def predict_all(checkpoint: str, data_dir: str, device):
    model, resolved = load_thermal_model(checkpoint, device)
    cls = PowerThermalDataset if resolved["inputs"] == "power" else ThermalDataset
    ds = cls(data_dir, augment=False)
    preds, truths, features = {}, {}, {}
    with torch.no_grad():
        for i, key in enumerate(ds.keys):
            item = ds[i]
            preds[key] = thermal_heatmap(model, item["x"].unsqueeze(0).to(device))[0, 0].cpu().numpy()
            truths[key] = item["thermal"][0].numpy()
            features[key] = ds.pairs[i][0]
    return preds, truths, features, resolved


def png(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    plt.imsave(buf, np.kron(arr, np.ones((3, 3))), cmap="inferno", vmin=0, vmax=1, origin="lower", format="png")
    return base64.b64encode(buf.getvalue()).decode()


def build_html(designs: list, blur_width: float, as_produced: dict) -> str:
    esc = html.escape

    def median(method, rows):
        return float(np.median([d["error"][method] for d in rows]))

    def lower_count(a, b, rows):
        return sum(d["error"][a] < d["error"][b] for d in rows)

    unseen = [d for d in designs if d["group"] == "test"]
    trained_circuits = {circuit(d["key"]) for d in designs if d["group"] == "train"}
    related = sum(circuit(d["key"]) in trained_circuits for d in unseen)
    blur_beats_old = lower_count("blur", "old", designs)
    sections = [(f"{len(unseen)} designs the new model never saw", unseen), (f"All {len(designs)} designs", designs)]

    def chart(title, rows):
        values = {m: median(m, rows) for m, _ in METHODS}
        top = max(values.values())
        bars = "".join(
            f"<div class='row'><div class='name'>{esc(label)}</div>"
            f"<div><div class='bar {m}' style='width:{100 * values[m] / top:.1f}%'></div></div>"
            f"<div class='num'>{values[m] * 1000:.1f}</div></div>"
            for m, label in METHODS
        )
        counts = (
            f"The new model had lower error than your saved model on {lower_count('new', 'old', rows)} of "
            f"{len(rows)} designs, and lower than the blur on {lower_count('new', 'blur', rows)} of {len(rows)}."
        )
        return f"<h3>{esc(title)}</h3>{bars}<p class='mut'>{esc(counts)}</p>"

    def design_card(d):
        cells = [("HotSpot (the target)", d["images"]["truth"], "")]
        best = min(d["error"], key=d["error"].get)
        for method, label in METHODS:
            note = f"error {d['error'][method] * 1000:.1f}" + (" (lowest)" if method == best else "")
            cells.append((label, d["images"][method], note))
        figures = "".join(
            f"<figure><img alt='{esc(label)} map for {esc(d['name'])}' src='data:image/png;base64,{img}'>"
            f"<figcaption>{esc(label)}<br><strong>{esc(note)}</strong></figcaption></figure>"
            for label, img, note in cells
        )
        return f"<div class='card'><h4>{esc(d['name'])}</h4><div class='maps'>{figures}</div></div>"

    groups = ""
    for key, title in GROUPS:
        rows = sorted((d for d in designs if d["group"] == key), key=lambda d: d["name"])
        if not rows:
            continue
        body = "".join(design_card(d) for d in rows)
        if key == "test":
            groups += f"<h2>{esc(title)} ({len(rows)})</h2>{body}"
        else:
            groups += f"<details><summary>{esc(title)} ({len(rows)})</summary>{body}</details>"

    verdict = (
        f"On the {len(unseen)} designs the new model never saw, the typical error score was "
        f"{median('old', unseen) * 1000:.1f} for your saved model, {median('new', unseen) * 1000:.1f} for the "
        f"new model and {median('blur', unseen) * 1000:.1f} for the blur."
    )
    return "".join(
        [
            "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
            "<meta name='viewport' content='width=device-width, initial-scale=1'>",
            "<title>Thermal model comparison</title><style>",
            ":root{color-scheme:light dark;--bg:#fcfcfb;--card:#fff;--fg:#0b0b0b;--mut:#52514e;--line:#e0dfda;--old:#2a78d6;--new:#eb6834;--blur:#1baf7a}",
            "@media(prefers-color-scheme:dark){:root{--bg:#1a1a19;--card:#242321;--fg:#fff;--mut:#c3c2b7;--line:#3a3933;--old:#3987e5;--new:#d95926;--blur:#199e70}}",
            "body{background:var(--bg);color:var(--fg);font:17px/1.55 system-ui,sans-serif;max-width:60rem;margin:0 auto;padding:1.5rem 1rem 3rem}",
            ".card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:.8rem 1rem;margin:.8rem 0}",
            ".card h4{margin:0 0 .5rem}.mut{color:var(--mut)}",
            ".row{display:grid;grid-template-columns:minmax(0,18rem) minmax(0,1fr) 3.5rem;gap:.75rem;align-items:center;margin:.5rem 0}",
            ".name{font-size:.95rem}.bar{height:1.1rem;border-radius:0 4px 4px 0;min-width:2px}.num{text-align:right;font-weight:600;font-variant-numeric:tabular-nums}",
            ".bar.old{background:var(--old)}.bar.new{background:var(--new)}.bar.blur{background:var(--blur)}",
            ".maps{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.6rem}figure{margin:0}figure img{width:100%;image-rendering:pixelated}",
            "figcaption{font-size:.8rem;line-height:1.35;margin-top:.25rem}",
            ".scale{height:.8rem;max-width:20rem;border-radius:3px;background:linear-gradient(90deg,#000004,#420a68,#932667,#dd513a,#fca50a,#fcffa4)}",
            ".ends{display:flex;justify-content:space-between;max-width:20rem;font-size:.85rem}",
            "details{margin-top:1.5rem}summary{cursor:pointer;font-weight:600}",
            "@media(max-width:40rem){.maps{grid-template-columns:repeat(2,minmax(0,1fr))}.row{grid-template-columns:minmax(0,1fr) 3.5rem}.name{grid-column:1/-1}}",
            "</style></head><body>",
            "<h1>Did the power map improve the thermal predictions?</h1>",
            f"<div class='card'><p><strong>{esc(verdict)}</strong> Lower is better.</p>",
            f"<p>The blur uses no neural network, yet it has lower error than your saved model on {blur_beats_old} "
            f"of {len(designs)} designs. The power map it blurs is the same one HotSpot was given.</p>",
            "<p class='mut'>&ldquo;Never saw&rdquo; means not used to train the new model or to choose which version "
            f"to keep. For {related} of these {len(unseen)}, the same circuit built on another chip technology or "
            "variant was in training. This is one training run on one split.</p></div>",
            "<h2>Typical error (shorter bar = more accurate)</h2>",
            "".join(chart(title, rows) for title, rows in sections),
            "<p class='mut'>The all-designs chart includes designs the new model trained on, so it flatters the new "
            "model. Your saved model has no training record, so which designs it trained on is not recorded.</p>",
            "<h2>How to read this</h2><ul>",
            "<li><strong>Error score:</strong> the average squared difference from HotSpot, times 1,000. The chart "
            "shows the middle (median) design.</li>",
            "<li><strong>Same treatment for all:</strong> each prediction is stretched so its coolest point is 0 and "
            "its hottest is 1. Without that step the middle error across all designs is "
            f"{as_produced['old'] * 1000:.1f} for your saved model and {as_produced['new'] * 1000:.1f} for the new one.</li>",
            "<li><strong>The two models differ in more than the map:</strong> the new one also gets rescaled and "
            "blurred inputs, and your saved model's training settings are not recorded. This page does not show "
            "how much the map alone contributes; separate test runs are summarised in DESIGN_RUNS.md.</li>",
            f"<li><strong>The blur</strong> uses width {blur_width:g} (in map cells), chosen on the new model's "
            "training designs.</li>",
            "<li><strong>HotSpot is a simulator</strong> that was fed this same power map. Matching it does not show "
            "how hot a real chip gets, and no temperatures in degrees are predicted.</li></ul>",
            "<p>Map colours (each map has its own scale):</p><div class='scale'></div>"
            "<div class='ends'><span>coolest</span><span>hottest</span></div>",
            groups,
            "</body></html>",
        ]
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="util/ml/congestion/data")
    ap.add_argument("--old", default="util/ml/congestion/checkpoints/thermal_best.pt")
    ap.add_argument("--new", default="util/ml/congestion/checkpoints/power/thermal_best.pt")
    ap.add_argument("--out", default="util/ml/congestion/experiments/thermal_compare_report.html")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    old, truths, features, old_info = predict_all(args.old, args.data_dir, device)
    new, new_truths, _, new_info = predict_all(args.new, args.data_dir, device)
    if old_info["inputs"] != "raw" or new_info["inputs"] != "power":
        raise SystemExit("--old must be a raw-input model and --new a power-input model")
    if set(truths) != set(new_truths):
        raise SystemExit("The two models saw different sets of designs")
    with open(args.new + ".json") as f:
        split = json.load(f)
    group_of = {k: g for g in ("train", "val", "test") for k in split[f"{g}_keys"]}
    if set(group_of) != set(truths):
        raise SystemExit("The data directory does not match the new model's recorded training split")

    estimates = {k: load_power_estimate(power_path(features[k])) for k in truths}
    width = choose_blur(estimates, truths, split["train_keys"])

    designs = []
    for key in sorted(truths):
        maps = {
            "old": rescale(old[key]),
            "new": rescale(new[key]),
            "blur": rescale(gaussian_filter(estimates[key], width)),
        }
        designs.append(
            {
                "name": key.removesuffix("_base"),
                "key": key,
                "group": group_of[key],
                "error": {m: error(v, truths[key]) for m, v in maps.items()},
                "images": {m: png(v) for m, v in {**maps, "truth": truths[key]}.items()},
            }
        )
    as_produced = {
        m: float(np.median([error(p[k], truths[k]) for k in truths])) for m, p in (("old", old), ("new", new))
    }

    with open(args.out, "w") as f:
        f.write(build_html(designs, width, as_produced))
    print(f"blur width {width:g}")
    for group in ("test", "val", "train", None):
        rows = [d for d in designs if group is None or d["group"] == group]
        med = {m: np.median([d["error"][m] for d in rows]) * 1000 for m, _ in METHODS}
        print(
            f"{group or 'all':5s} n={len(rows):2d} median error x1000: "
            + "  ".join(f"{m}={v:.2f}" for m, v in med.items())
            + f"  new<old {sum(d['error']['new'] < d['error']['old'] for d in rows)}"
            + f"  new<blur {sum(d['error']['new'] < d['error']['blur'] for d in rows)}"
        )
    for d in designs:
        if d["group"] == "test":
            print("  test", d["name"], {m: round(v * 1000, 2) for m, v in d["error"].items()})
    print(f"as produced (all): old={as_produced['old'] * 1000:.2f} new={as_produced['new'] * 1000:.2f}")
    print(f"Report -> {args.out}")


if __name__ == "__main__":
    main()
