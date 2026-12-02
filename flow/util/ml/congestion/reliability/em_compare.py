"""
Compare electromigration rankings of several runs of one design, and tabulate runs of different designs or nets.

The first directory is the reference; each other directory is compared with it unit by unit (same wire and via ids)
when it is the same design, tag, net and geometry, for example the same design at another switching-activity scale.
Runs that are not comparable are listed with the reason. The summary table covers every run.

From flow/, after em_ranking.py has been run on every directory:
  python3 util/ml/congestion/reliability/em_compare.py --dirs util/ml/congestion/experiments/em/nangate45_gcd_base \\
      util/ml/congestion/experiments/em/nangate45_gcd_base_act0.5 --out util/ml/congestion/experiments/em/compare_gcd

Writes compare.json and compare.html into --out. Not a lifetime or signoff result.
"""

import argparse
import hashlib
import html
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import em_core  # noqa: E402
import em_ranking  # noqa: E402

UNIFORM_SCALE_TOLERANCE = 0.02
NEAR_TIE_PCT = 1.0
KINDS = ("wire", "via")


def _read(directory, name):
    return em_core.read_json(os.path.join(directory, name))


def load_run(directory: str) -> dict:
    ranking, meta, geometry = _read(directory, "ranking.json"), _read(directory, "meta.json"), _read(directory, "geometry.json")
    canonical = json.dumps({"wires": geometry["wires"], "vias": geometry["vias"]}, sort_keys=True, separators=(",", ":"))
    return {
        "dir": directory, "design": meta["design"], "tag": meta["tag"], "net": meta["net"],
        "net_type": meta.get("net_type", "power"), "activity_scale": meta.get("activity_scale", 1.0),
        "total_current_a": ranking["design"]["total_current_a"], "power_source": ranking["design"]["power_source"],
        "geometry_key": hashlib.sha256(canonical.encode()).hexdigest(),
        "units": {u["id"]: {"kind": u["kind"], "j": u["j_ma_cm2"], "layer": u["layer"], "x": u["x"], "y": u["y"]}
                  for u in ranking["units"]},
        "checks": {c["id"]: em_ranking._status(c) for c in ranking["checks"]},
        "top_layer": ranking["assumptions"]["top_layer"], "grid_rows": ranking["grid_rows"],
        "n_unmatched_rows": ranking["design"]["n_unmatched_rows"],
    }


def comparable(a: dict, b: dict) -> tuple:
    for key, word in (("design", "design"), ("tag", "tag"), ("net", "net"), ("geometry_key", "power-grid geometry")):
        if a[key] != b[key]:
            shown = "" if key == "geometry_key" else f" ({a[key]} against {b[key]})"
            return False, f"different {word}{shown}"
    return True, ""


def tie_group(units: dict, kind: str) -> list:
    """Ids of the units of one kind tied with the highest J."""
    js = {i: u["j"] for i, u in units.items() if u["kind"] == kind}
    if not js:
        return []
    cut = max(js.values()) * (1 - em_ranking.TIE_RELATIVE)
    return sorted(i for i, j in js.items() if j >= cut)


def tie_margin_pct(units: dict, kind: str):
    """Percent by which the top tie group's J exceeds the next distinct J of the same kind; None if there is none."""
    js = [u["j"] for u in units.values() if u["kind"] == kind]
    if not js:
        return None
    top = max(js)
    rest = [j for j in js if j < top * (1 - em_ranking.TIE_RELATIVE)]
    return (1 - max(rest) / top) * 100 if rest else None


def compare_pair(ref: dict, other: dict, kind: str) -> dict:
    a = {i: u["j"] for i, u in ref["units"].items() if u["kind"] == kind}
    b = {i: u["j"] for i, u in other["units"].items() if u["kind"] == kind}
    common = sorted(set(a) & set(b))
    rho = em_core.spearman([a[i] for i in common], [b[i] for i in common]) if len(common) >= 2 else float("nan")
    worst_ref, worst_other = tie_group(ref["units"], kind), tie_group(other["units"], kind)
    return {
        "kind": kind, "n_common": len(common), "only_ref": sorted(set(a) - set(b)), "only_other": sorted(set(b) - set(a)),
        "current_ratio": other["total_current_a"] / ref["total_current_a"],
        "spearman": None if math.isnan(rho) else rho,
        "overlap_worst10": em_core.worst_overlap([a[i] for i in common], [b[i] for i in common]) if common else None,
        "worst_ref": worst_ref, "worst_other": worst_other, "worst_same": set(worst_ref) == set(worst_other),
        "margin_ref_pct": tie_margin_pct(ref["units"], kind), "margin_other_pct": tie_margin_pct(other["units"], kind),
    }


def _worst(run, kind):
    group = tie_group(run["units"], kind)
    return (group[0], run["units"][group[0]]["j"], len(group)) if group else (None, None, 0)


def summary_rows(runs: list) -> list:
    rows = []
    for r in runs:
        row = {"dir": r["dir"], "design": r["design"], "net": r["net"], "scale": r["activity_scale"],
               "total_current_a": r["total_current_a"], "A1a": r["checks"].get("A1a"), "A2": r["checks"].get("A2")}
        for kind in KINDS:
            unit, j, tied = _worst(r, kind)
            row.update({f"worst_{kind}_id": unit, f"worst_{kind}_j": j, f"worst_{kind}_tied": tied})
        rows.append(row)
    return rows


def _scale_ratio(ref, other):
    return other["activity_scale"] / ref["activity_scale"]


def pair_sentences(ref: dict, other: dict, pair_results: dict) -> list:
    label = os.path.basename(os.path.normpath(other["dir"]))
    current = "ground return current" if ref["net_type"] == "ground" else "supply current"
    ratio, scale = other["total_current_a"] / ref["total_current_a"], _scale_ratio(ref, other)
    out = []
    if scale != 1:
        out.append(
            f"{label}: input-port switching activity set to {scale:g}x the reference (clock activity and leakage unchanged); "
            f"total {current} changed to {ratio:.2f}x."
        )
        if abs(ratio / scale - 1) <= UNIFORM_SCALE_TOLERANCE:
            out.append(
                "The current changed by the same factor as the input-port activity (within 2%); this only shows the ranking "
                "is unchanged under that scaling."
            )
        else:
            out.append(
                f"The current changed by {ratio:.2f}x for a {scale:g}x change in input-port activity; only the data switching "
                "on the input ports was scaled, so the rest of the load did not follow."
            )
    else:
        out.append(f"{label}: total {current} changed to {ratio:.2f}x.")
    if ref["power_source"]["file"] != other["power_source"]["file"]:
        out.append(
            f"The reference takes total power from {ref['power_source']['file']} and this run from {other['power_source']['file']}, "
            "so the current ratio carries the rounding of the coarser one."
        )
    for kind, p in pair_results.items():
        rho = "n/a" if p["spearman"] is None else f"{p['spearman']:.3f}"
        overlap = "n/a" if p["overlap_worst10"] is None else f"{p['overlap_worst10'] * 100:.0f}%"
        margins = [m for m in (p["margin_ref_pct"], p["margin_other_pct"]) if m is not None]
        if p["worst_same"]:
            verdict = "unchanged"
        elif margins and min(margins) < NEAR_TIE_PCT:
            verdict = f"changed between two near-tied groups (margin {min(margins):.2f}%)"
        else:
            verdict = "changed"
        text = (
            f"{kind.capitalize()} order agreement {rho}; worst 10% of {em_ranking.KIND_PLURAL[kind]} in common {overlap}; "
            f"worst {kind} {verdict}."
        )
        if p["only_ref"] or p["only_other"]:
            text += f" {len(p['only_ref'])} {em_ranking.KIND_PLURAL[kind]} only in the reference and {len(p['only_other'])} only in this run are left out of the agreement."
        out.append(text)
    return out


def build_compare(dirs: list) -> dict:
    runs = [load_run(d) for d in dirs]
    ref, pairs, skipped = runs[0], [], []
    for other in runs[1:]:
        ok, reason = comparable(ref, other)
        if not ok:
            skipped.append({"dir": other["dir"], "reason": reason})
            continue
        results = {k: compare_pair(ref, other, k) for k in KINDS if any(u["kind"] == k for u in ref["units"].values())}
        pairs.append({"ref": ref["dir"], "other": other["dir"], "scale_ratio": _scale_ratio(ref, other), "classes": results,
                      "sentences": pair_sentences(ref, other, results)})
    return {"reference": ref["dir"], "summary": summary_rows(runs), "pairs": pairs, "not_comparable": skipped,
            "runs": [{k: v for k, v in r.items() if k not in ("units", "grid_rows")} for r in runs]}


def _num(v, fmt):
    return "n/a" if v is None else format(v, fmt)


def build_html(report: dict) -> str:
    esc = html.escape
    answers = [s for p in report["pairs"] for s in p["sentences"]]
    answers += [f"{os.path.basename(os.path.normpath(s['dir']))} was not compared with the reference: {s['reason']}." for s in report["not_comparable"]]
    if any(p["scale_ratio"] != 1 for p in report["pairs"]):
        answers.append("The activity change is applied to the input-port switching activity of OpenROAD's power report (clock activity and leakage are unchanged); it does not stand for real workload activity (no VCD or SAIF).")
    cards = "".join(f"<div class='card'><p>{esc(t)}</p></div>" for t in answers)
    rows = "".join(
        f"<tr><td>{esc(os.path.basename(os.path.normpath(r['dir'])))}</td><td>{esc(r['design'])}</td><td>{esc(r['net'])}</td>"
        f"<td>{r['scale']:g}</td><td>{r['total_current_a']:.4g}</td>"
        f"<td>{esc(str(r['worst_wire_id']))} ({_num(r['worst_wire_j'], '.4g')})</td>"
        f"<td>{esc(str(r['worst_via_id']))} ({_num(r['worst_via_j'], '.4g')})</td><td>{esc(str(r['A1a']))}</td><td>{esc(str(r['A2']))}</td></tr>"
        for r in report["summary"]
    )
    pair_rows = "".join(
        f"<tr><td>{esc(os.path.basename(os.path.normpath(p['other'])))}</td><td>{k}</td><td>{c['n_common']}</td>"
        f"<td>{c['current_ratio']:.3f}</td><td>{_num(c['spearman'], '.4f')}</td><td>{_num(c['overlap_worst10'], '.0%')}</td>"
        f"<td>{'yes' if c['worst_same'] else 'no'}</td></tr>"
        for p in report["pairs"] for k, c in p["classes"].items()
    )
    return "".join([
        "<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Power grid wear ranking comparison</title><style>",
        "body{font:17px/1.55 system-ui,sans-serif;max-width:60rem;margin:0 auto;padding:1.5rem 1rem}",
        ".card{border:1px solid #ccc;border-radius:10px;padding:.5rem 1rem;margin:.5rem 0}",
        "table{border-collapse:collapse;width:100%;font-size:.9rem}td,th{border-bottom:1px solid #ddd;padding:.4rem;text-align:right}",
        "th:first-child,td:first-child{text-align:left}.t{overflow-x:auto}",
        "</style></head><body><h1>Power grid wear ranking comparison</h1>",
        f"<p>Reference: {esc(os.path.basename(os.path.normpath(report['reference'])))}.</p>",
        "<h2>Short answers</h2>", cards,
        "<h2>Against the reference</h2><div class='t'><table><tr><th>Run</th><th>Class</th><th>Units in common</th>"
        "<th>Current ratio</th><th>Rank agreement</th><th>Worst-10% in common</th><th>Same worst unit</th></tr>",
        pair_rows, "</table></div>",
        "<h2>All runs</h2><div class='t'><table><tr><th>Run</th><th>Design</th><th>Net</th><th>Activity scale</th>"
        "<th>Total current (A)</th><th>Worst wire (J, MA/cm²)</th><th>Worst via (J, MA/cm²)</th><th>A1a</th><th>A2</th></tr>",
        rows, "</table></div></body></html>",
    ])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dirs", nargs="+", required=True, help="run directories; the first is the reference")
    ap.add_argument("--out", required=True, help="directory for compare.json and compare.html")
    args = ap.parse_args()
    em_core.refuse_protected(args.out, "--out")
    report = build_compare(args.dirs)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "compare.json"), "w") as f:
        json.dump(report, f, allow_nan=False)
    with open(os.path.join(args.out, "compare.html"), "w") as f:
        f.write(build_html(report))
    for p in report["pairs"]:
        for s in p["sentences"]:
            print(f"[em] {s}")
    for s in report["not_comparable"]:
        print(f"[em] {s['dir']}: not compared: {s['reason']}")
    print(f"[em] wrote {args.out}/compare.json and compare.html")


if __name__ == "__main__":
    main()
