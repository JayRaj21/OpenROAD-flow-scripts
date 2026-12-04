"""
Build one standalone PDF summarising what the tools on this branch can do and what they found.

From flow/:
  python3 util/ml/congestion/report_pdf.py [--out FILE] [--author NAME]

Tables and pictures are computed from the stored results under data/, checkpoints/ and experiments/, which are
not in git. The wording of findings that need a whole study behind them is typed here from the dev log
(DESIGN_RUNS.md) and README.md, and marked "from the dev log". Writes only the PDF.
"""

import argparse
import datetime
import json
import os
import statistics
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.textpath import TextToPath  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
for sub in ("reliability", "inference", "training", "models"):
    sys.path.insert(0, os.path.join(HERE, sub))

import em_core  # noqa: E402
import em_overview  # noqa: E402

PAGE_W, PAGE_H, MARGIN = 8.27, 11.69, 0.75
WIDTH = PAGE_W - 2 * MARGIN
INK, MUTED, RULE, SHADE, ACCENT = "#14181d", "#5b6570", "#c8ced6", "#eef1f5", "#1f5fa8"
_MEASURE = TextToPath()


def text_width(text, size, bold=False):
    prop = FontProperties(family="DejaVu Sans", size=size, weight="bold" if bold else "normal")
    return _MEASURE.get_text_width_height_descent(text, prop, ismath=False)[0] / 72.0


def wrap(text, width, size, bold=False):
    lines, line = [], ""
    for word in str(text).split():
        trial = f"{line} {word}".strip()
        if line and text_width(trial, size, bold) > width:
            lines.append(line)
            line = word
        else:
            line = trial
    return lines + [line] if line else lines or [""]


class Doc:
    """A top-to-bottom page layout; every block starts a new page when it does not fit."""

    def __init__(self, pdf):
        self.pdf, self.fig, self.y, self.page = pdf, None, 0.0, 0

    def new_page(self):
        self.finish()
        self.page += 1
        self.fig = plt.figure(figsize=(PAGE_W, PAGE_H))
        self.y = MARGIN

    def finish(self):
        if self.fig is None:
            return
        self.fig.text(0.5, 0.4 / PAGE_H, str(self.page), ha="center", fontsize=8, color=MUTED)
        self.pdf.savefig(self.fig)
        plt.close(self.fig)
        self.fig = None

    def need(self, height):
        if self.fig is None or self.y + height > PAGE_H - MARGIN:
            self.new_page()

    def put(self, x, y, text, size, color=INK, bold=False):
        self.fig.text(x / PAGE_W, 1 - y / PAGE_H, text, fontsize=size, color=color, va="top", ha="left",
                      family="DejaVu Sans", weight="bold" if bold else "normal", parse_math=False)

    def rect(self, x, y, w, h, color):
        self.fig.add_artist(plt.Rectangle((x / PAGE_W, 1 - (y + h) / PAGE_H), w / PAGE_W, h / PAGE_H,
                                          transform=self.fig.transFigure, color=color, zorder=-1))

    def text(self, text, size=9.5, color=INK, bold=False, indent=0.0, gap=0.08, bullet=None):
        lead = size * 1.38 / 72
        lines = wrap(text, WIDTH - indent, size, bold)
        self.need(lead * min(len(lines), 3))
        for i, line in enumerate(lines):
            self.need(lead)
            if bullet and i == 0:
                self.put(MARGIN + indent - 0.16, self.y, bullet, size, MUTED)
            self.put(MARGIN + indent, self.y, line, size, color, bold)
            self.y += lead
        self.y += gap

    def bullets(self, items, size=9.5):
        for item in items:
            self.text(item, size=size, indent=0.22, gap=0.03, bullet="•")
        self.y += 0.06

    def title(self, text):
        for line in wrap(text, WIDTH, 17, True):
            self.need(0.34)
            self.put(MARGIN, self.y, line, 17, INK, True)
            self.y += 0.32
        self.y += 0.05

    def heading(self, text, new_page=False):
        if new_page:
            self.new_page()
        self.need(2.2)
        self.y += 0.1
        self.put(MARGIN, self.y, text, 13.5, ACCENT, True)
        self.y += 0.25
        self.rect(MARGIN, self.y, WIDTH, 0.012, ACCENT)
        self.y += 0.12

    def sub(self, text):
        self.need(0.8)
        self.y += 0.04
        self.text(text, size=10.5, bold=True, gap=0.04)

    def table(self, header, rows, widths, size=8.4, caption=None):
        total = sum(widths)
        cols = [WIDTH * w / total for w in widths]
        lead, pad = size * 1.32 / 72, 0.05

        def cells(row, bold):
            return [wrap(c, w - 2 * pad, size, bold) for c, w in zip(row, cols)]

        def draw(row, bold, shade):
            wrapped = cells(row, bold)
            height = lead * max(len(c) for c in wrapped) + 2 * pad
            if shade:
                self.rect(MARGIN, self.y, WIDTH, height, SHADE)
            x = MARGIN
            for lines, w in zip(wrapped, cols):
                for i, line in enumerate(lines):
                    self.put(x + pad, self.y + pad + i * lead, line, size, INK, bold)
                x += w
            self.y += height
            self.rect(MARGIN, self.y, WIDTH, 0.006, RULE)

        head_h = lead * max(len(c) for c in cells(header, True)) + 2 * pad
        self.need(head_h + 3 * (lead + 2 * pad) + (0.3 if caption else 0))
        if caption:
            self.text(caption, size=8.8, color=MUTED, gap=0.03)
        draw(header, True, True)
        for row in rows:
            height = lead * max(len(c) for c in cells(row, False)) + 2 * pad
            if self.y + height > PAGE_H - MARGIN:
                self.new_page()
                draw(header, True, True)
            draw(row, False, False)
        self.y += 0.14

    def images(self, items, height=None):
        """items: (array in 0..1, caption). One row, equal squares."""
        gap = 0.16
        side = min((WIDTH - gap * (len(items) - 1)) / len(items), height or 9)
        captions = [wrap(c, side, 7.8) for _, c in items]
        cap_h = 7.8 * 1.3 / 72 * max(len(c) for c in captions)
        self.need(side + cap_h + 0.2)
        x = MARGIN
        for (array, _), lines in zip(items, captions):
            ax = self.fig.add_axes([x / PAGE_W, 1 - (self.y + side) / PAGE_H, side / PAGE_W, side / PAGE_H])
            ax.imshow(array, cmap="inferno", vmin=0, vmax=1, origin="lower", interpolation="nearest")
            ax.set_axis_off()
            for i, line in enumerate(lines):
                self.put(x, self.y + side + 0.04 + i * 7.8 * 1.3 / 72, line, 7.8, MUTED)
            x += side + gap
        self.y += side + cap_h + 0.2

    def bars(self, groups, series, ylabel, caption):
        """Grouped bars with a zero baseline; series: (name, values, colour)."""
        height = 2.1
        self.need(height + 0.7)
        ax = self.fig.add_axes([(MARGIN + 0.45) / PAGE_W, 1 - (self.y + height) / PAGE_H, (WIDTH - 0.5) / PAGE_W,
                                (height - 0.25) / PAGE_H])
        x = np.arange(len(groups))
        w = 0.8 / len(series)
        for i, (name, values, colour) in enumerate(series):
            bars = ax.bar(x + (i - (len(series) - 1) / 2) * w, values, w * 0.94, label=name, color=colour)
            ax.bar_label(bars, fmt="%.2f", fontsize=7.5, color=INK)
        ax.set_xticks(x, groups, fontsize=8)
        ax.tick_params(axis="y", labelsize=7.5)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.margins(y=0.18)
        ax.set_ylim(bottom=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7.5, frameon=False)
        self.y += height + 0.3
        self.text(caption, size=8.4, color=MUTED)


# ---------------------------------------------------------------- data

def load(path):
    with open(path) as f:
        return json.load(f)


def thermal_data():
    import compare_thermal_report as report
    data = os.path.join(HERE, "data")
    split = load(os.path.join(HERE, "checkpoints", "power", "thermal_best.pt.json"))
    saved, truths, features, _ = report.predict_all(os.path.join(HERE, "checkpoints", "thermal_best.pt"), data, "cpu")
    powered, _, _, _ = report.predict_all(os.path.join(HERE, "checkpoints", "power", "thermal_best.pt"), data, "cpu")
    estimates = {k: report.load_power_estimate(report.power_path(p)) for k, p in features.items()}
    width = report.choose_blur(estimates, truths, split["train_keys"])
    maps = {k: {"truth": truths[k], "saved": report.rescale(saved[k]), "power": report.rescale(powered[k]),
                "blur": report.rescale(gaussian_filter(estimates[k], width))} for k in truths}
    errors = {k: {m: report.error(v[m], v["truth"]) * 1000 for m in ("saved", "blur", "power")} for k, v in maps.items()}
    return {"maps": maps, "errors": errors, "split": split, "width": width, "features": features}


def ir_data():
    stored = load(os.path.join(HERE, "experiments", "symmetric_eval.json"))
    per = {}
    for run in stored["runs"]:
        if run["track"] != "irdrop" or run["arch"] not in ("unet32", "fno") or run.get("frac", 1.0) != 1.0:
            continue
        for design, scores in run["designs"].items():
            for mode in ("P0", "P1"):
                per.setdefault((run["arch"], mode), {}).setdefault(design, []).append(scores[mode]["heldout_mse"])
    nets = {key: {d: statistics.mean(v) for d, v in by.items()} for key, by in per.items()}
    base = stored["baselines"]["irdrop"]
    const = {d: v["heldout_mse"] for d, v in base["const_mean|P0"].items()}
    pick = lambda key: {d: v["heldout_mse"] for d, v in base[key].items()}
    return {"nets": nets, "const": const, "blur": pick("blur_sel|P1"), "const_stretched": pick("const_mean|P1"),
            "blur_fitted": pick("blur_sel|P1+A")}


def run_ranking(name):
    return load(os.path.join(HERE, "experiments", "em", name, "ranking.json"))


def comparison(name):
    return load(os.path.join(HERE, "experiments", "em", name, "compare.json"))


def worst(ranking, kind):
    return max((u for u in ranking["units"] if u["kind"] == kind), key=lambda u: u["j_ma_cm2"])


def pct(value):
    return f"{100 * value:.1f}%"


# ---------------------------------------------------------------- sections

def summary(doc, thermal, ir, author):
    errors = thermal["errors"]
    lower = sum(e["blur"] < e["saved"] for e in errors.values())
    designs = len(ir["const"])
    wins = {a: sum(ir["nets"][(a, "P0")][d] < ir["const"][d] for d in ir["const"]) for a in ("unet32", "fno")}
    mid = {a: 1000 * statistics.median(ir["nets"][(a, "P0")][d] for d in ir["const"]) for a in ("unet32", "fno")}
    mid_const = 1000 * statistics.median(ir["const"].values())
    doc.new_page()
    doc.title("Heat, voltage drop and wiring wear on OpenROAD chip designs")
    byline = f"Research summary, {datetime.date.today():%d %B %Y}" + (f" · {author}" if author else "")
    doc.text(byline + ". Branch thermal-solver of OpenROAD-flow-scripts.", size=9, color=MUTED)
    doc.heading("Summary")
    doc.text("Three questions, studied on routed designs from the open-source OpenROAD flow:")
    doc.bullets(["Heat: can a small neural network predict a chip's heat map quickly, in place of a thermal simulator?",
                 "Voltage drop: can one predict how far the supply voltage sags across the power grid (IR drop)?",
                 "Wiring wear: which power wires and vias are most exposed to electromigration, the slow movement of "
                 "metal under current?"])
    doc.sub("Main findings")
    doc.bullets([
        f"Heat: the saved default network has higher error than a plain blur of an estimated power map on {lower} of "
        f"{len(errors)} designs. Giving the network that power map helps a great deal, but it is the same map the "
        "simulator was given, and in a family-by-family test the network still did not beat the blur.",
        f"IR drop: no network was shown to beat a blur or a single constant value. Scored as produced, the two network "
        f"types were closer than the constant on {wins['unet32']} and {wins['fno']} of {designs} designs (middle error U-Net "
        f"{mid['unet32']:.1f}, FNO {mid['fno']:.1f}, constant {mid_const:.1f}).",
        "Electromigration: a tool ranks every power wire and via by current density. Which ones rank worst depends "
        "strongly on where power enters the chip, which is the largest uncertainty.",
        "Current limits (SkyWater 130 nm): under the tool's own supply model and at 90 °C nothing is over its limit, "
        "but that answer does not survive changing the temperature or how the via limit is read.",
        "A feedback loop that would use the heat model to steer cell placement failed its pre-set test and was not built.",
    ])
    doc.sub("What not to conclude")
    doc.bullets([
        "Nothing here was measured on a real chip, and nothing was compared with a commercial signoff tool. Every "
        "reference is itself a simulator or analysis tool.",
        "No lifetimes, no temperatures in degrees, no approval of any design.",
        "Independent review means a separate automated reviewer recomputing results; no outside human has checked this "
        "work. Fixes made after a review were often checked only by tests.",
    ])


def capabilities(doc):
    doc.heading("What the tools can do", new_page=True)
    doc.table(["Tool", "What it does", "Status"], [
        ["Data extraction", "Turns routed OpenROAD designs into layout features, HotSpot heat maps, IR-drop maps and a "
         "placement-based power estimate.", "Works. Thermal set: 30 designs on 6 chip technologies."],
        ["Thermal model", "Predicts a relative heat map (hotter or cooler, not degrees) from the layout, optionally "
         "with the power estimate.", "Runs. Does not beat a blur of the power estimate."],
        ["IR-drop model", "Predicts a relative voltage-drop map.", "Experimental. Not shown to beat simple baselines."],
        ["Electromigration ranking", "Ranks power-grid wires and vias by current density; Black's-equation temperature "
         "what-ifs; checks that currents balance; an HTML report per design.", "Works on nangate45 and sky130hd."],
        ["What-if studies", "Ground network; switching activity; where power enters (pin removed, four points, bump "
         "spacing); side-by-side comparison pages.", "Works; what-ifs only."],
        ["Current limits", "Compares each wire and via with the limits in the SkyWater technology file.",
         "Works; the answer depends on stated conditions."],
        ["research.py", "One command that builds a demo page across the three tracks, and serves it locally.", "Works."],
        ["Placement loop", "Would have used the heat model to steer placement.", "Failed its test; not built."],
        ["Congestion models", "The branch's starting point: predicts routing congestion.",
         "Not examined in this work; some entry scripts are broken."],
    ], [20, 52, 28])
    doc.table(["Term", "Meaning"], [
        ["OpenROAD", "Open-source tools that turn a circuit description into a chip layout"],
        ["HotSpot", "An open-source thermal simulator, used as the heat reference"],
        ["PDNSim", "OpenROAD's power-grid analysis, used as the voltage and current reference"],
        ["U-Net, FNO", "Two common kinds of neural network that turn one map into another"],
        ["nangate45, sky130, asap7, gf180, ihp-sg13g2", "Chip manufacturing technologies the designs were built for"],
        ["gcd, ibex, swerv, aes, jpeg, riscv32i", "Example circuits, from very small (gcd) to larger"],
    ], [38, 62])
    doc.text("Main commands, run from the repository's flow/ folder:", gap=0.04)
    doc.table(["Command (python3 util/ml/congestion/...)", "Result"], [
        ["research.py demo --design nangate45/gcd", "One page: heat, IR drop and electromigration for a design"],
        ["research.py list", "Which designs have which results"],
        ["inference/predict_thermal.py", "A predicted relative heat map"],
        ["reliability/extract_em_segments.py --design nangate45/gcd", "Currents and geometry from OpenROAD (needs Docker)"],
        ["reliability/em_ranking.py --dir <folder>", "The ranking and its report"],
        ["reliability/em_compare.py --dirs A B --out C", "How the ranking changes between two runs"],
        ["report_pdf.py", "This document"],
    ], [60, 40])


def thermal_section(doc, thermal):
    errors, split = thermal["errors"], thermal["split"]
    doc.heading("Heat (thermal)", new_page=True)
    doc.text("Reference: the HotSpot thermal simulator, fed a power map estimated from the placement (cell area weighted "
             "by cell type, at a fixed 10 W per square millimetre; not a power analysis). Maps are compared after each is "
             "stretched to run from its own lowest to its own highest value. Error is the mean squared difference times "
             "1,000; lower is closer.")
    doc.text("Known gap: the three ihp-sg13g2 designs received no cell-type weighting (their cell names are not "
             "recognised), so 3 of the 30 use plain cell area. Four other designs (the ibex builds on asap7, nangate45, sky130hd and sky130hs) each miss one cell out of thousands. Neither effect has been measured; fixing it is planned.",
             color=ACCENT)
    example = sorted(split["test_keys"])[0]
    maps = thermal["maps"][example]
    doc.images([(maps["truth"], "HotSpot (reference)"),
                (maps["saved"], f"Saved network, no power map: {errors[example]['saved']:.1f}"),
                (maps["blur"], f"Blur of the power map, no network: {errors[example]['blur']:.1f}"),
                (maps["power"], f"Network given the power map: {errors[example]['power']:.1f}")])
    doc.text(f"Example: {example.replace('_base', '')}, chosen by rule (first in alphabetical order of the designs never "
             "used to train the power-map network). In the pictures, bright is hotter and dark is cooler.", size=8.4, color=MUTED)
    groups = (("test_keys", "Never used to train the power-map network"), ("val_keys", "Used to choose its saved version"),
              ("train_keys", "Used to train it"))
    rows = []
    for key, name in groups + (("all", "All designs"),):
        members = list(errors) if key == "all" else split[key]
        rows.append([f"{name} ({len(members)})"] + [f"{statistics.median(errors[d][m] for d in members):.1f}"
                                                    for m in ("saved", "power", "blur")])
    doc.table(["Designs", "Saved network", "With power map", "Blur"], rows, [46, 18, 18, 18],
              caption=f"Middle (median) error. Blur width {thermal['width']:g} map cells, chosen on the training designs. "
                      "This is one training run; most rows are training data; of the 5 never-used designs 4 have the same "
                      "circuit in training and the network beat the blur on only 3. The family test below is the fair test.")
    doc.table(["Design", "Saved network", "With power map", "Blur"],
              [[d.replace("_base", "")] + [f"{errors[d][m]:.1f}" for m in ("saved", "power", "blur")]
               for d in sorted(split["test_keys"])], [46, 18, 18, 18],
              caption="The designs never used to train the power-map network, one by one. Most have the same circuit, on "
                      "another technology, in training.")
    analysis = load(os.path.join(HERE, "experiments", "family_holdout.json"))["analysis"]
    rows = [[name, str(row[0])] + [f"{row[1][m] * 1000:.1f}" for m in ("net", "blur", "linear")]
            for name, row in analysis["table"].items()]
    doc.sub("The stricter test: leave a whole circuit family out")
    doc.text("Networks were retrained with every build of one circuit left out, so each design was predicted by a network "
             "that had never seen that circuit. The rule for making it the default was written down before training. It "
             "did not pass. Errors pool 5 training runs, whose middle errors range from "
             f"{min(analysis['seed_medians']):.1f} to {max(analysis['seed_medians']):.1f}. 'Linear fit' is a simple "
             "per-pixel formula; 'coarse grid' means small chips that HotSpot simulated on a coarser grid.")
    doc.table(["Designs", "Count", "Network with power map", "Blur", "Linear fit"], rows, [40, 10, 22, 14, 14])
    doc.sub("Other thermal findings (from the dev log)")
    doc.table(["Question", "Finding", "Checked"], [
        ["Does a Fourier neural operator (FNO) beat the U-Net?", "At first yes. Once every predictor was treated alike, "
         "its lead was not shown.", "Reviewed"],
        ["Does scaling the inputs matter?", "It roughly halves the U-Net's error and removes FNO's lead.", "Reviewed"],
        ["Was the first blur baseline fair?", "No, it was mis-scaled. Conclusions built on it were withdrawn.", "Reviewed"],
        ["Where does the power-map gain come from?", "Mostly from the map itself: with scaled and blurred inputs but no "
         "map, error stayed near 20 against about 2 with it (5 designs).", "Reviewer's own runs, not repeated"],
    ], [34, 48, 18])


def ir_section(doc, ir, thermal):
    doc.heading("Voltage drop on the power grid (IR drop)")
    doc.text("Reference: PDNSim, OpenROAD's power-grid analysis. Networks were trained with each circuit family left out in "
             "turn, several times with different random starts. Error as above (mean squared difference times 1,000).")
    designs = sorted(ir["const"])
    med = lambda values: f"{1000 * statistics.median(values[d] for d in designs):.1f}"
    wins = lambda values, const: str(sum(values[d] < const[d] for d in designs))
    unet, fno = ("unet32", "FNO")
    doc.table(["Method", "Error", "Closer than the constant on"], [
        ["U-Net", med(ir["nets"][("unet32", "P0")]), wins(ir["nets"][("unet32", "P0")], ir["const"])],
        ["Fourier neural operator", med(ir["nets"][("fno", "P0")]), wins(ir["nets"][("fno", "P0")], ir["const"])],
        ["One constant value everywhere", med(ir["const"]), "-"],
    ], [50, 20, 30], caption=f"As produced (nothing stretched). Middle error over {len(designs)} designs.")
    doc.table(["Method", "Error", "Closer than the constant on"], [
        ["U-Net", med(ir["nets"][("unet32", "P1")]), wins(ir["nets"][("unet32", "P1")], ir["const_stretched"])],
        ["Fourier neural operator", med(ir["nets"][("fno", "P1")]), wins(ir["nets"][("fno", "P1")], ir["const_stretched"])],
        ["Blur of where the cells are", med(ir["blur"]), wins(ir["blur"], ir["const_stretched"])],
        ["One constant value, treated the same way", med(ir["const_stretched"]), "-"],
    ], [50, 20, 30], caption="Every map stretched to run from 0 to 1 first, the constant included.")
    below = {a: sum(ir["nets"][(a, "P1")][d] < ir["blur_fitted"][d] for d in designs) for a in ("unet32", "fno")}
    doc.table(["Method", "Error", "Networks closer than it on"], [
        ["Blur scaled to fit (two numbers, set on training designs)", med(ir["blur_fitted"]),
         f"U-Net {below['unet32']}, FNO {below['fno']} of {len(designs)}"],
    ], [50, 20, 30], caption="A fairer-to-the-blur comparison, flagged as favouring the blur. The stored verdict for both "
                             "networks here is 'worse'.")
    doc.bullets([
        "No network is shown to beat the plain blur or the constant guess, and against the scaled blur both are worse.",
        "The two ways of scoring disagree strongly: stretching raises the networks' error. The stored report says the "
        "stretched comparisons say little about the unscaled networks.",
        "The pre-set test compared stretched network maps with the unstretched constant; on that comparison the networks "
        "were closer on only 5 and 6 of 30 designs. That is not a like-for-like count.",
        "An earlier large win over the blur came from a mis-scaled blur and was withdrawn.",
        "The likely limit is the reference labels or the inputs (power and power-grid information), not the network "
        "design. This has not been tested.",
    ])
    doc.heading("Placement feedback loop")
    doc.text("The plan was to use the thermal model to choose cell placement density. A go/no-go test with rules written "
             "in advance failed on all three counts: on two designs even the HotSpot reference did not respond to density "
             "in a steady order, and a blur of cell density ranked the placement variants better than the model did. The "
             "loop was not built. (From the dev log; one random seed, four designs.)")


def em_section(doc):
    doc.heading("Electromigration: ranking power wires and vias")
    doc.text("For every wire piece and via in the power grid, the current from OpenROAD's analysis is divided by its "
             "cross-section to give current density J. Black's equation turns J and an assumed temperature into a lifetime "
             "relative to the first piece to fail. At one uniform temperature that order is simply the order of J. A via is "
             "the small vertical link between two metal layers; 'wires' below counts grid wire rectangles, each ranked by "
             "its most stressed piece.")
    names = ("gcd", "ibex", "swerv")
    runs = {d: run_ranking(f"nangate45_{d}_base") for d in names}
    rows = []
    for d in names:
        r = runs[d]
        die = load(os.path.join(HERE, "experiments", "em", f"nangate45_{d}_base", "geometry.json"))["die"]
        wire, via = worst(r, "wire"), worst(r, "via")
        counts = {k: sum(u["kind"] == k for u in r["units"]) for k in ("wire", "via")}
        watts = (r["design"].get("power_source") or {}).get("watts")
        rows.append([d, f"{die[2] - die[0]:.1f} µm", f"{watts * 1000:.1f} mW" if watts else "not recorded",
                     f"{counts['wire']} / {counts['via']}", f"{wire['j_ma_cm2']:.2f} ({wire['layer']})",
                     f"{via['j_ma_cm2']:.2f} ({via['layer']})"])
    doc.table(["Design", "Die width", "Power", "Wires / vias", "Worst wire J", "Worst via J"], rows,
              [12, 13, 13, 14, 22, 26], caption="Technology nangate45, power network. J in millions of amps per square cm.")
    doc.bars(list(names), [("worst wire", [worst(runs[d], "wire")["j_ma_cm2"] for d in names], "#2a78d6"),
                           ("worst via", [worst(runs[d], "via")["j_ma_cm2"] for d in names], "#c8780f")],
             "J (MA/cm²)", "A higher value does not make a design less reliable: loads are assumed and power enters each "
             "design differently.")
    rows = []
    for d in names:
        for kind in ("wire", "via"):
            counts = em_overview.temperature_counts(runs[d], kind)
            if counts:
                same, total, smallest = counts
                rows.append([d, kind, f"{same} of {total}", f"{smallest:g} °C" if smallest is not None else "none"])
    doc.sub("What temperature changes")
    doc.text("This is the only part where Black's equation adds something: the hottest parts of the die are assumed 5 to "
             "40 °C above the coolest, following the shape of the HotSpot map, with textbook constants: a 105 °C base and 24 "
             "combinations (4 spreads, 3 activation energies, 2 current exponents). The two worst gcd vias are only 0.3% "
             "apart, so its via change at 5 °C is a what-if, not a finding.")
    doc.table(["Design", "Piece", "Worst piece unchanged", "Smallest spread that changes it"], rows, [20, 15, 30, 35])
    doc.sub("Other results")
    doc.bullets([
        "Ground network (gcd, ibex): the same loads return through the ground grid; the ranking works the same way.",
        "Switching activity on the inputs halved or doubled (gcd and ibex only): the order barely changes (agreement 0.94 "
        "or higher out of 1). "
        "This is not real workload activity.",
        "Balance check: on all 14 nangate45 runs of that study, via currents with their direction add up to the supply "
        "current (0.99995 to 1.00007). It reuses OpenROAD's own circuit, so it is not independent of it.",
        "Not ranked: metal inside cells and the links from the grid to the cell pins. A one-off independent solve found "
        "the largest such link carrying 111% (gcd) and 99.9% (ibex) of the busiest ranked lowest-layer wire's current.",
        "Corrected along the way: on ibex and swerv the design's own power pin is the supply (first stated otherwise).",
    ])


def supply_section(doc):
    doc.heading("Electromigration: where power enters")
    doc.text("The designs have no real package or pad layout, so the same loads were re-analysed with made-up supply "
             "layouts. 'Kept' counts how many of the 10 worst wires and vias as designed are still in the worst 10.")
    labels = {"design": "as designed", "nopin": "own power pin removed", "quad": "four points near quarter centres"}
    rows = []
    for d in ("gcd", "ibex", "swerv"):
        c = comparison(f"compare_{d}_supply")
        kept = {p["other"]: p["supply_answer"]["classes"] for p in c["pairs"] if "supply_answer" in p}
        for row in c["summary"]:
            k = kept.get(row["dir"])
            rows.append([d, labels.get(row["supply"], row["supply"]), str(row.get("sources_total") or "-"),
                         f"{row['drop_pct']:.2f}%",
                         f"{k['wire']['kept']} / {k['via']['kept']}" if k else "reference"])
    doc.table(["Design", "Layout", "Supply points", "Worst IR drop", "Kept wires / vias"], rows, [12, 36, 16, 16, 20])
    doc.bullets([
        "On ibex and swerv the worst wires and vias change a lot. gcd has only 12 possible supply points, and its four "
        "quarter points collapse to 2 because it has one power strap.",
        "A supply point is a grid node tied to the supply; one bump covers several of them.",
        "'Own pin removed' is extreme: a single bump in one corner on ibex and three bumps on swerv.",
        "Vias come in tied stacks of three, which exaggerates how many 'leave' the worst 10.",
        "A drop above about 10% means the design could not run like that; the analysis keeps the loads fixed anyway.",
    ])
    doc.sub("Bump spacing, with every bump position used")
    rows = []
    for d in ("ibex", "swerv"):
        for r in comparison(f"compare_{d}_bumps_i1")["scan"]:
            rows.append([d, f"{r['pitch_um']:g} µm", str(r["bumps_kept"]), f"{r['drop_pct']:.2f}%",
                         f"{r['worst_via_j']:.2f}", f"{r['kept_vs_ref_wire']} / {r['kept_vs_ref_via']}"])
    doc.table(["Design", "Spacing", "Bumps", "Worst IR drop", "Worst via J", "Kept wires / vias"], rows,
              [14, 16, 12, 18, 18, 22])
    doc.text("On swerv, wider spacing raised the worst drop and kept fewer of the original worst pieces at every step; "
             "ibex showed no such pattern. These are observations on eight layouts, not a proven effect of spacing. A first "
             "version of this scan could not measure spacing at all, because the tool silently used only some bump "
             "positions.")


def limits_section(doc):
    doc.heading("Electromigration: comparison with current limits (SkyWater 130 nm)", new_page=True)
    doc.text("The technology file states average current limits per layer at 90 °C (for example 2.8 mA per µm of width "
             "for the first metal layer; a fixed number of mA per via). Via limits are read per individual cut.")
    names = ("gcd", "ibex", "aes", "riscv32i", "jpeg")
    runs = {d: run_ranking(f"sky130hd_{d}_base") for d in names}
    rows = []
    for d in names:
        lim = runs[d]["limits"]
        top = lim["top"][0]
        a2 = next(c for c in runs[d]["checks"] if c.get("id") == "A2")
        hot = next(x for x in lim["derated"] if x["t_c"] == 105)
        used = [x for x in lim["per_layer"] if x.get("max_usage") is not None]
        rows.append([d, pct(top["usage"]) + f" ({top['layer']})", str(sum(x.get("n_over") or 0 for x in used)),
                     str(sum(x.get("n_near") or 0 for x in used)),
                     {True: "pass", False: "fail", None: "not computed"}[a2.get("passed")],
                     f"{hot['n_over']} of {hot['n_combinations']}", str(lim["per_array"]["n_over"])])
    doc.table(["Design", "Most used", "Over at 90 °C", "50% or more", "Balance check",
               "Over at 105 °C (estimate)", "Over if limit is per via group"], rows, [11, 17, 11, 11, 14, 18, 18])
    doc.sub("Read every row with these conditions")
    doc.bullets([
        "The headline 'nothing over' holds only at 90 °C or below, reading via limits per cut, with the analysis tool's "
        "supply model and default switching activity.",
        "The 105 °C column is an estimate made by scaling the limit with Black's equation (6 combinations of its "
        "constants: 'of 6' counts those with anything over). It is not part of the technology file. The power figures "
        "come from a 25 °C cell library.",
        "The top metal layer (met5) is not compared: the model treats all of it as supply points.",
        "Reading via limits per cut comes from a comment in the technology file and was not confirmed against another "
        "reference. Every 'most used' figure is a via between the two top layers (via4), and the resistance values used "
        "for that via and the one below look low and are unverified.",
        "The balance check could be computed only for gcd. On the others a few cells report negative power, and the check "
        "is marked not computed rather than passed.",
        "On four designs the most used via was matched to the current by a special rule, verified against the circuit.",
        "'Nothing over' does not mean safe: links to cells, metal inside cells, real activity and AC limits are not "
        "checked.",
    ])


def closing(doc):
    doc.heading("How far to trust this", new_page=True)
    doc.table(["Level", "What it applies to"], [
        ["Recomputed by a reviewer's own code", "Current densities, via matching and the current-limit usage figures."],
        ["Re-run and reproduced by a reviewer", "The family test and the power-input and comparison scores."],
        ["Reviewed once, fixes checked by tests", "Most report wording and the last round of each feature."],
        ["Not reviewed", "The written reading of the family test (its numbers were reproduced)."],
        ["Not checked against anything external", "All of it: no silicon, no commercial tool, no outside human reviewer."],
    ], [32, 68])
    doc.sub("Mistakes found and corrected")
    doc.text("Review repeatedly caught wrong statements, which is why the conditions above are spelled out: a mis-scaled "
             "blur baseline; a wrong account of how power enters two designs; a bump study that could not measure what it "
             "was meant to; a blur picture that was not the one scored; and, most recently, missing cell-type weighting on "
             "one technology (found; not yet fixed).")
    doc.heading("Next steps")
    doc.bullets([
        "Redo the three ihp-sg13g2 designs with correct cell weighting and rerun the thermal analyses.",
        "Compare the electromigration results with an established or open-source tool.",
        "Include the links from the grid to the cells; use real switching activity; model the short-wire (Blech) effect.",
        "Better thermal references from a per-cell power analysis, and an IR-drop model given current information.",
    ])
    doc.heading("Reproducing the results")
    doc.text("The code, tests and dev log are in the repository. The routed designs, extracted data, trained models and "
             "result files are not: they live on the author's machine. Regenerating them needs Docker, OpenROAD and "
             "HotSpot and many hours; the Docker image is not pinned to exact versions, so figures may not match exactly. "
             "The README in flow/util/ml/congestion lists the commands, and DESIGN_RUNS.md records every experiment, "
             "including those that failed.")


def build(out, author=""):
    plt.rcParams["pdf.fonttype"] = 42  # real, selectable text
    thermal, ir = thermal_data(), ir_data()
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with PdfPages(out, metadata={"Title": "Heat, voltage drop and wiring wear on OpenROAD designs",
                                 "Author": author, "Creator": "report_pdf.py"}) as pdf:
        doc = Doc(pdf)
        summary(doc, thermal, ir, author)
        capabilities(doc)
        thermal_section(doc, thermal)
        ir_section(doc, ir, thermal)
        em_section(doc)
        supply_section(doc)
        limits_section(doc)
        closing(doc)
        doc.finish()
    return doc.page


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(HERE, "experiments", "report", "research_summary.pdf"))
    ap.add_argument("--author", default="", help="name to print; none by default")
    args = ap.parse_args()
    em_core.refuse_protected(os.path.dirname(os.path.abspath(args.out)), "--out")
    if not args.out.endswith(".pdf"):
        raise SystemExit("--out must be a .pdf file")
    pages = build(args.out, args.author)
    print(f"{pages} pages -> {os.path.relpath(args.out)}")


if __name__ == "__main__":
    main()
