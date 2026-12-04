"""
One local HTML page (and advice.json) that groups the most stressed power-grid wires and vias of an existing EM run
by cause and lists fixes that could be tried. It changes no design and checks no fix: every recommendation is untested.

From flow/, after extract_em_segments.py and em_ranking.py have filled the run folder (sky130hd only: the technology
file must give current limits):
  python3 util/ml/congestion/reliability/em_advise.py --dir util/ml/congestion/experiments/em/sky130hd_aes_base

Writes advice.html (or --out) and advice.json beside it. Today's logs and reports are read from --flow-dir: give the
checkout that built the design when this one does not hold them.
"""

import argparse
import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
from collections import Counter

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import em_core  # noqa: E402
from em_overview import STYLE, esc  # noqa: E402

RUN_FILES = ("ranking.json", "geometry.json", "meta.json", em_core.IR_REPORT)
JSON_NAME = "advice.json"
UNVERIFIED = "unverified"
NOT_RECORDED = "not recorded"
TOP_LAYER, STRAP_LAYER, RAIL_LAYER = "met5", "met4", "met1"
TOP_UNITS = 20
GROUP_UNITS_SHOWN = 10
USAGE_TOLERANCE = 1e-6
WIDTH_TOLERANCE_UM = 0.001
CUT_COUNT_EPSILON = 1e-9
CHANCE_DRAWS = 2000
CHANCE_SEED = 1
# A reviewer built the aes grid with pdngen at changed strap widths, outside this tool; these are what that one-off run showed.
ONE_OFF_WIDTH_UM = 3.02
ONE_OFF_STACKS = "via from 5 to 8 cuts, via2 and via3 from 4 to 7"
GROUP_NAMES = {
    "E1": "Top-layer vias (met4 to met5) at or above the near line",
    "E2": "Lower via stacks where the reading of the limit decides",
    "E3": "met1 rails at or above the near line",
    "E4": "met4 straps at or above the near line",
}
LOG_METRICS = {
    "6_report.json": (
        ("Setup worst slack", "finish__timing__setup__ws"),
        ("Setup total negative slack", "finish__timing__setup__tns"),
        ("Hold worst slack", "finish__timing__hold__ws"),
        ("Hold total negative slack", "finish__timing__hold__tns"),
        ("Max slew violations", "finish__timing__drv__max_slew"),
        ("Max capacitance violations", "finish__timing__drv__max_cap"),
        ("Max fan-out violations", "finish__timing__drv__max_fanout"),
        ("Setup violation count", "finish__timing__drv__setup_violation_count"),
        ("Hold violation count", "finish__timing__drv__hold_violation_count"),
        ("Cell area", "finish__design__instance__area"),
        ("Total power (W)", "finish__power__total"),
    ),
    "5_2_route.json": (
        ("Routing DRC errors", "detailedroute__route__drc_errors"),
        ("Nets with antenna violations", "detailedroute__antenna__violating__nets"),
        ("Routing completion: routed net count (make must also finish without error)", "detailedroute__route__net"),
    ),
}
REPORT_FILES = (
    ("Routing DRC report", "5_route_drc.rpt"),
    ("Antenna report after detailed routing", "drt_antennas.log"),
    ("Antenna report after global routing", "grt_antennas.log"),
    ("Final timing report", "6_finish.rpt"),
)


def _read_text(path: str) -> str:
    try:
        with open(path) as f:
            return f.read()
    except OSError as e:
        raise SystemExit(f"{path} cannot be read ({type(e).__name__}: {e}); nothing was written.") from None


def load_run(run_dir: str) -> dict:
    missing = [name for name in RUN_FILES if not os.path.isfile(os.path.join(run_dir, name))]
    if missing:
        raise SystemExit(f"{run_dir} has no {', '.join(missing)}; nothing was written.")
    run = {name.split(".")[0]: em_core.read_json(os.path.join(run_dir, name)) for name in RUN_FILES if name.endswith(".json")}
    if not run["ranking"].get("limits"):
        raise SystemExit(f"{run_dir}/ranking.json has no comparison with current limits (the technology file gives none), so there "
                         "is nothing to advise on; nothing was written.")
    return run


def _cut_layers(tlef: str) -> dict:
    """Cut layer name -> its WIDTH, SPACING and both ENCLOSURE pairs."""
    out = {}
    for name, body in re.findall(r"^LAYER[ \t]+(\S+)[ \t]*\n(.*?)^END[ \t]+\1[ \t]*$", _read_text(tlef), re.M | re.S):
        if not re.search(r"^\s*TYPE\s+CUT\s*;", body, re.M):
            continue
        width = re.search(r"^\s*WIDTH\s+([0-9.]+)\s*;", body, re.M)
        spacing = re.search(r"^\s*SPACING\s+([0-9.]+)\s*;", body, re.M)
        enc = {side: re.search(rf"^\s*ENCLOSURE\s+{side}\s+([0-9.]+)\s+([0-9.]+)\s*;", body, re.M) for side in ("BELOW", "ABOVE")}
        if width and spacing and all(enc.values()):
            out[name] = {"width": float(width.group(1)), "spacing": float(spacing.group(1)),
                         **{side: (float(m.group(1)), float(m.group(2))) for side, m in enc.items()}}
    return out


def cut_rule(tlef: str) -> dict:
    """Cut layer -> width, spacing and the metal overhang needed below and above (um), from the CUT layer definitions."""
    return {name: {"width": c["width"], "spacing": c["spacing"], "enc_below": max(c["BELOW"]), "enc_above": max(c["ABOVE"])}
            for name, c in _cut_layers(tlef).items()}


def check_generate_rules(tlef: str, cut: str, lower: str, upper: str) -> list:
    """Names of the VIARULE GENERATE rules for this cut, after checking each gives the CUT layer's own numbers."""
    layer = _cut_layers(tlef)[cut]
    names = []
    for name, body in re.findall(r"^VIARULE[ \t]+(\S+)[ \t]+GENERATE.*?\n(.*?)^END[ \t]+\1[ \t]*$", _read_text(tlef), re.M | re.S):
        if not re.search(rf"LAYER\s+{cut}\s*;", body):
            continue
        enc = {metal: (float(a), float(b)) for metal, a, b in
               re.findall(r"LAYER\s+(\S+)\s*;\s*ENCLOSURE\s+([0-9.]+)\s+([0-9.]+)\s*;", body)}
        rect = re.search(r"RECT\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s*;", body)
        pitch = re.search(r"SPACING\s+([0-9.]+)\s+BY\s+([0-9.]+)\s*;", body)
        expected = layer["width"] + layer["spacing"]
        if not (rect and pitch and enc.get(lower) == layer["BELOW"] and enc.get(upper) == layer["ABOVE"]
                and math.isclose(float(rect.group(3)) - float(rect.group(1)), layer["width"])
                and all(math.isclose(float(v), expected) for v in pitch.groups())):
            raise SystemExit(f"{tlef}: via rule {name} and cut layer {cut} give different numbers, so the cut arithmetic is not "
                             "trustworthy; nothing was written.")
        names.append(name)
    return names


def wide_spacing(tlef: str, layer: str):
    """(width threshold, spacing above it, spacing below it) of the layer's first wide-metal rule, or None."""
    block = re.search(rf"^LAYER[ \t]+{layer}[ \t]*\n(.*?)^END[ \t]+{layer}[ \t]*$", _read_text(tlef), re.M | re.S)
    table = block and re.search(r"^\s*SPACINGTABLE\b([^;]*);", block.group(1), re.M)
    rows = [(float(a), float(b)) for a, b in re.findall(r"WIDTH\s+([0-9.]+)\s+([0-9.]+)", table.group(1))] if table else []
    return (rows[1][0], rows[1][1], rows[0][1]) if len(rows) > 1 else None


def max_cuts(width_um: float, cut: float, spacing: float, enc: float) -> int:
    """Cuts that fit side by side across a strap of this width."""
    return max(0, math.floor((width_um - 2 * enc - cut) / (cut + spacing) + CUT_COUNT_EPSILON) + 1)


def min_width(n: int, cut: float, spacing: float, enc: float) -> float:
    return n * cut + (n - 1) * spacing + 2 * enc


def _strap(wires: list, layer: str, x: float, y: float):
    """(width, centre x, centre y) of the narrowest wire rectangle of this layer holding the point, or None."""
    t = WIDTH_TOLERANCE_UM
    found = [(round(min(x1 - x0, y1 - y0), 3), (x0 + x1) / 2, (y0 + y1) / 2) for name, x0, y0, x1, y1 in wires
             if name == layer and x0 - t <= x <= x1 + t and y0 - t <= y <= y1 + t]
    return min(found, default=None)


def unit_usage(ranking: dict, geometry: dict, limits: dict, order: dict) -> list:
    """Usage (current over limit) of every ranked wire and via that has a limit, with its place and size."""
    stored = ranking["limits"]
    skipped = {u["id"] for u in stored["undefined"]}
    offsets = {u["id"]: u["offset_match"] for u in stored["top"]}
    wires_by_layer = {}
    for wire in geometry["wires"]:
        wires_by_layer.setdefault(wire[0], []).append(wire)
    out = []
    for u in ranking["units"]:
        if u["id"] in skipped:
            continue
        straps, columns = {}, {}
        if u["kind"] == "wire":
            metals, cut, n_cuts = [u["layer"]], None, None
            x, y = u["x"], u["y"]
            limit = limits["wire_ma_per_um"].get(u["layer"])
            if limit is None:
                continue
            allowed_ma = u["width_um"] * limit
            straps[u["layer"]] = u["width_um"]
        else:
            via = geometry["vias"][int(u["id"][1:])]
            metals = sorted(via["metals"], key=order.__getitem__)
            cut, n_cuts = limits["cut_between"].get(tuple(metals)), via["n_cuts"]
            x, y = via["x"], via["y"]
            limit = limits["via_ma_per_cut"].get(cut)
            if limit is None:
                continue
            allowed_ma = n_cuts * limit
            for metal in metals:
                found = _strap(wires_by_layer.get(metal, []), metal, x, y)
                straps[metal] = None if found is None else found[0]
                if found is not None:
                    columns[metal] = found[1:]
        out.append({
            "id": u["id"], "kind": u["kind"], "metals": metals, "cut": cut, "x": x, "y": y, "current_a": u["current_a"],
            "n_cuts": n_cuts, "usage": round(u["current_a"] * 1000 / allowed_ma, 9),
            "per_array_usage": None if cut is None else round(u["current_a"] * 1000 / limit, 9),
            "offset_match": offsets.get(u["id"], NOT_RECORDED), "strap_width_um": straps, "strap_centre_um": columns,
        })
    return sorted(out, key=lambda u: -u["usage"])


def _layer_of(unit: dict) -> str:
    return unit["metals"][0] if unit["kind"] == "wire" else unit["cut"]


def check_usage(units: list, stored: dict) -> None:
    """Stop unless the recomputed usage gives the ranking's own limit figures."""
    by_id = {u["id"]: u for u in units}
    problems = []
    for top in stored["top"]:
        found = by_id.get(top["id"])
        if found is None or abs(found["usage"] - top["usage"]) > USAGE_TOLERANCE:
            problems.append(f"{top['id']}: stored usage {top['usage']}, recomputed {found and found['usage']}")
    for layer in stored["per_layer"]:
        chosen = [u["usage"] for u in units if u["kind"] == layer["kind"] and _layer_of(u) == layer["layer"]]
        n_near = sum(stored["near_fraction"] <= v <= 1 for v in chosen)
        worst = max(chosen, default=None)
        if n_near != layer["n_near"] or worst is None or abs(worst - layer["max_usage"]) > USAGE_TOLERANCE:
            problems.append(f"{layer['layer']} {layer['kind']}: stored n_near {layer['n_near']} and max usage {layer['max_usage']}, "
                            f"recomputed {n_near} and {worst}")
    if problems:
        raise SystemExit("The recomputed usage does not match ranking.json, so no advice is written: " + "; ".join(problems))


def group_units(units: list, near: float) -> dict:
    """Group id -> its units (highest usage first); "other" holds units at or above the near line that fit no group."""
    groups = {key: [] for key in (*GROUP_NAMES, "other")}
    for u in units:
        if u["kind"] == "via" and TOP_LAYER in u["metals"]:
            key = "E1" if u["usage"] >= near else None
        elif u["kind"] == "via" and u["per_array_usage"] > 1 and u["usage"] <= 1:
            key = "E2"
        elif u["usage"] >= near:
            key = {("wire", RAIL_LAYER): "E3", ("wire", STRAP_LAYER): "E4"}.get((u["kind"], _layer_of(u)), "other")
        else:
            key = None
        if key:
            groups[key].append(u)
    return groups


def column_counts(members: list, metal: str, axis: int) -> dict:
    """Strap centre coordinate (um) -> number of these vias on that strap."""
    return dict(sorted(Counter(round(u["strap_centre_um"][metal][axis], 3) for u in members
                               if metal in u["strap_centre_um"]).items()))


def cuts_that_fit(unit: dict, rule: dict):
    """(across the met4 strap, across the met5 strap) for a met4-met5 via, or None when a strap was not found."""
    # pdngen needs both metals' overhangs to fit inside the crossing, so the larger one limits both directions
    lower, upper = unit["strap_width_um"].get(STRAP_LAYER), unit["strap_width_um"].get(TOP_LAYER)
    if lower is None or upper is None:
        return None
    enc = max(rule["enc_below"], rule["enc_above"])
    return max_cuts(lower, rule["width"], rule["spacing"], enc), max_cuts(upper, rule["width"], rule["spacing"], enc)


def _item(name: str, source: str, value) -> dict:
    return {"item": name, "source": source, "value": UNVERIFIED if value is None else value,
            "status": UNVERIFIED if value is None else "recorded"}


def _report_value(path: str, name: str):
    if not os.path.isfile(path):
        return None
    text = _read_text(path)
    if name == "6_finish.rpt":
        counts = re.findall(r"^((?:max \w+|setup|hold) violation count) (\d+)", text, re.M)
        return ", ".join(f"{label} {n}" for label, n in counts) or None
    if not text.strip():
        return "file is empty"
    if name == "5_route_drc.rpt":
        entries = len(re.findall(r"^\s*violation type:", text, re.M))
        if entries:
            return f"{entries} entries marked 'violation type'"
    return f"{len(text.splitlines())} lines, not interpreted"


def flow_baseline(flow_dir: str, platform: str, design: str, variant: str):
    """Values from the logs and reports of one flow variant, and the files among them that are not there."""
    items, missing = [], []
    for name, metrics in LOG_METRICS.items():
        relative = os.path.join("logs", platform, design, variant, name)
        path = os.path.join(flow_dir, relative)
        if os.path.isfile(path):
            data = em_core.read_json(path)
        else:
            data = {}
            missing.append(relative)
        items += [dict(_item(label, f"{relative}: {key}", data.get(key)), key=key) for label, key in metrics]
    for label, name in REPORT_FILES:
        relative = os.path.join("reports", platform, design, variant, name)
        path = os.path.join(flow_dir, relative)
        if not os.path.isfile(path):
            missing.append(relative)
        items.append(_item(label, relative, _report_value(path, name)))
    return items, missing


def run_baseline(run_dir: str, units: list, net: str) -> list:
    """Values from the EM run itself, and the checks nothing here provides."""
    ir = em_core.parse_ir_summary(os.path.join(run_dir, em_core.IR_REPORT))
    over = sum(u["usage"] > 1 for u in units)
    other = "VSS" if net == "VDD" else "VDD"
    return [
        _item(f"{net} worst IR drop", f"{em_core.IR_REPORT} of the EM run",
              None if ir is None else f"{ir['worst_drop_v']:g} V ({ir['drop_pct']:g}%)"),
        _item(f"{other} worst IR drop", f"not checked by this tool: only the {net} run is read", None),
        dict(_item("Current-limit usage of each unit", f"ranking.json (all values in {JSON_NAME})",
                   f"{len(units)} units, {over} over their limit"), n_over=over),
        _item("Power grid connectivity", "the flow's own check is commented out in scripts/pdn.tcl", None),
    ]


def _md5(path: str):
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def design_match(flow_dir: str, platform: str, design: str, variant: str, tag: str) -> dict:
    """Whether the baseline's 6_final.def is byte-identical to the analysed run's: "matches", "differs" or "unverified"."""
    analysed = os.path.join(em_core.FLOW_DIR, "results", platform, design, tag, "6_final.def")
    baseline = os.path.join(flow_dir, "results", platform, design, variant, "6_final.def")
    found = _md5(analysed), _md5(baseline)
    state = UNVERIFIED if None in found else "matches" if found[0] == found[1] else "differs"
    return {"state": state, "analysed_def": analysed, "baseline_def": baseline}


def already_failing(items: list) -> list:
    """Sentences for the baseline checks that do not hold even before any change."""
    values = {b["key"]: b["value"] for b in items if "key" in b and isinstance(b["value"], (int, float))}
    out = []
    for word, kind in (("Setup", "setup"), ("Hold", "hold")):
        parts = [("worst slack", values.get(f"finish__timing__{kind}__ws"), " ns"),
                 ("total negative slack", values.get(f"finish__timing__{kind}__tns"), " ns"),
                 ("violations", values.get(f"finish__timing__drv__{kind}_violation_count"), "")]
        (_, slack, _), (_, total, _), (_, count, _) = parts
        if (slack or 0) < 0 or (total or 0) < 0 or (count or 0) > 0:
            shown = ", ".join(f"{name} {value:.6g}{unit}" if name == "violations" else f"{name} {value:.3g}{unit}"
                              for name, value, unit in parts if value is not None)
            out.append(f"{word} timing is ALREADY FAILING: {shown}.")
    for label, key in (("Max slew", "finish__timing__drv__max_slew"), ("Max capacitance", "finish__timing__drv__max_cap"),
                       ("Max fan-out", "finish__timing__drv__max_fanout"), ("Routing DRC", "detailedroute__route__drc_errors"),
                       ("Antenna", "detailedroute__antenna__violating__nets")):
        if values.get(key, 0) > 0:
            out.append(f"{label} check is ALREADY FAILING: {values[key]:g} violations.")
    over = next((b["n_over"] for b in items if "n_over" in b), 0)
    if over:
        out.append(f"The current limit is ALREADY EXCEEDED by {over} units.")
    return out


def chance_maximum(positions: list, n: int) -> dict:
    """The busiest strap's count when n of the vias at these strap positions are picked at random: median and 95th percentile."""
    rng = random.Random(CHANCE_SEED)
    maxima = sorted(max(Counter(rng.sample(positions, n)).values()) for _ in range(CHANCE_DRAWS))
    return {"median": statistics.median(maxima), "p95": maxima[math.ceil(0.95 * len(maxima)) - 1]}


def _clustering(members: list, vias: list, metal: str, axis: int):
    """Observed busiest strap among the members beside what chance gives, or None when no strap was found."""
    observed = column_counts(members, metal, axis)
    if not observed:
        return None
    positions = [round(u["strap_centre_um"][metal][axis], 3) for u in vias if metal in u["strap_centre_um"]]
    n = sum(observed.values())
    return {"observed_max": max(observed.values()), "n": n, "n_vias": len(positions), **chance_maximum(positions, n)}


def _find_line(path: str, pattern: str):
    """(line number, stripped line) of the first match, or None."""
    for number, line in enumerate(_read_text(path).splitlines(), 1):
        if re.search(pattern, line):
            return number, line.strip()
    return None


def platform_facts(flow_dir: str, platform: str, design: str) -> dict:
    """The lines of the platform files that set the grid and the via rule, as "path:line" with their text."""
    pdn = f"platforms/{platform}/pdn.tcl"
    config = f"platforms/{platform}/config.mk"
    own = f"designs/{platform}/{design}/config.mk"
    wanted = [
        (pdn, r"^\s*define_pdn_grid\b.*-pins\b"),
        *((pdn, rf"^\s*add_pdn_stripe\b.*-layer\s+\{{{metal}\}}") for metal in (RAIL_LAYER, STRAP_LAYER, TOP_LAYER)),
        (pdn, rf"^\s*add_pdn_connect\b.*\{{{RAIL_LAYER} {STRAP_LAYER}\}}"),
        (pdn, rf"^\s*add_pdn_connect\b.*\{{{STRAP_LAYER} {TOP_LAYER}\}}"),
        (config, r"^\s*export\s+PDN_TCL\b"),
    ]
    lines = []
    for relative, pattern in wanted:
        found = _find_line(os.path.join(flow_dir, relative), pattern)
        if found:
            lines.append(f"{relative}:{found[0]}  {found[1]}")
    own_path = os.path.join(flow_dir, own)
    if not os.path.isfile(own_path):
        override = f"{own} was not found, so whether the design sets its own PDN_TCL is {UNVERIFIED}."
    else:
        found = _find_line(own_path, r"^\s*(export\s+)?PDN_TCL\b")
        override = (f"{own} does not set its own PDN_TCL." if found is None
                    else f"{own} sets its own PDN_TCL at line {found[0]}: {found[1]}")
    return {"lines": lines, "override": override}


def block_lines(path: str, start_pattern: str, name: str) -> str:
    """"first-last" line numbers of a LEF block."""
    start = _find_line(path, start_pattern)
    for number, line in enumerate(_read_text(path).splitlines(), 1):
        if start and number > start[0] and line.split() == ["END", name]:
            return f"{start[0]}-{number}"
    return "not found"


def advise(run_dir: str, flow_dir: str, near: float, variant: str) -> dict:
    """Everything the page and advice.json show."""
    run = load_run(run_dir)
    ranking, meta = run["ranking"], run["meta"]
    stored = ranking["limits"]
    tlef = os.path.join(flow_dir, meta["tech_lef"])
    if not os.path.isfile(tlef):
        raise SystemExit(f"{tlef} does not exist; nothing was written.")
    limits = em_core.parse_current_limits(tlef)
    order = em_core.layer_order(tlef)
    units = unit_usage(ranking, run["geometry"], limits, order)
    check_usage(units, stored)
    if not units:
        raise SystemExit("No wire or via could be compared with a limit; nothing was written.")
    platform, design = meta["design"].split("/")
    cut = limits["cut_between"][(STRAP_LAYER, TOP_LAYER)]
    rule = cut_rule(tlef)[cut]
    rule_names = check_generate_rules(tlef, cut, STRAP_LAYER, TOP_LAYER)
    top_vias = [u for u in units if u["kind"] == "via" and u["cut"] == cut]
    fits = [cuts_that_fit(u, rule) for u in top_vias]
    groups = group_units(units, near)
    facts = platform_facts(flow_dir, platform, design)
    facts["tlef"] = meta["tech_lef"]
    facts["cut_lines"] = block_lines(tlef, rf"^LAYER\s+{cut}\s*$", cut)
    facts["wide_spacing"] = wide_spacing(tlef, STRAP_LAYER)
    facts["strap_lines"] = block_lines(tlef, rf"^LAYER\s+{STRAP_LAYER}\s*$", STRAP_LAYER)
    config = f"platforms/{platform}/config.mk"
    routing = _find_line(os.path.join(flow_dir, config), rf"^\s*export\s+MAX_ROUTING_LAYER\s*\??=\s*{TOP_LAYER}\b")
    facts["top_routes_signals"] = None if routing is None else f"{config}:{routing[0]}"
    match = design_match(flow_dir, platform, design, variant, meta["tag"])
    from_flow, missing = flow_baseline(flow_dir, platform, design, variant)
    if match["state"] != "matches":
        status = "not comparable" if match["state"] == "differs" else "match unverified"
        from_flow = [dict(b, status=status) if b["status"] == "recorded" else b for b in from_flow]
    from_run = run_baseline(run_dir, units, ranking["design"]["net"])
    facts["rules"] = [f"{name} (lines {block_lines(tlef, rf'^VIARULE[ \t]+{name}[ \t]+GENERATE', name)})" for name in rule_names]
    return {
        "design": ranking["design"], "variant": variant, "near": near, "stored": stored, "checks": ranking["checks"],
        "cut": cut, "rule": rule, "facts": facts, "units": units, "groups": groups,
        "e1_columns": column_counts(groups["E1"], STRAP_LAYER, 0), "e1_rows": column_counts(groups["E1"], TOP_LAYER, 1),
        "all_columns": column_counts(top_vias, STRAP_LAYER, 0), "all_rows": column_counts(top_vias, TOP_LAYER, 1),
        "n_top_vias": len(top_vias),
        "n_formula_matches": sum(f is not None and f[0] * f[1] == u["n_cuts"] for u, f in zip(top_vias, fits)),
        "chance_columns": _clustering(groups["E1"], top_vias, STRAP_LAYER, 0),
        "chance_rows": _clustering(groups["E1"], top_vias, TOP_LAYER, 1),
        "baseline": from_flow + from_run, "match": match, "missing": missing,
        "flow_dir": os.path.realpath(flow_dir), "platform_design": (platform, design),
        "failing": already_failing(from_run + ([] if match["state"] == "differs" else from_flow)),
    }


def _percent(usage: float) -> str:
    return f"{usage * 100:.0f}%" if usage >= 1 else f"{usage * 100:.1f}%"


def _name(unit: dict) -> str:
    return f"{unit['id']} at x {unit['x']:.2f}, y {unit['y']:.2f} um"


def _para(*sentences) -> str:
    return "".join(f"<p>{esc(s)}</p>" for s in sentences)


def _list(items) -> str:
    return "<ul>" + "".join(f"<li>{esc(t)}</li>" for t in items) + "</ul>"


def _table(ident: str, head: list, rows: list) -> str:
    body = "".join("<tr>" + "".join(f"<td>{esc(cell)}</td>" for cell in row) + "</tr>" for row in rows)
    return (f"<div class='t'><table id='{ident}'><tr>" + "".join(f"<th>{esc(h)}</th>" for h in head)
            + f"</tr>{body}</table></div>")


def _worst(report: dict, kind: str, layer: str):
    return next((u for u in report["units"] if u["kind"] == kind and _layer_of(u) == layer), None)


def _hot_range(report: dict, usage: float):
    """The usage range at 105 C, scaled from the ranking's own estimate for its worst unit; None if it has none."""
    hot = next((d for d in report["stored"]["derated"] if d["t_c"] == 105), None)
    if hot is None:
        return None
    worst = report["stored"]["top"][0]["usage"]
    return usage * hot["lowest"] / worst, usage * hot["highest"] / worst


def _hot_text(report: dict, usage: float) -> str:
    found = _hot_range(report, usage)
    return NOT_RECORDED if found is None else f"{_percent(found[0])} to {_percent(found[1])}"


def _conditions(report: dict) -> list:
    design, stored = report["design"], report["stored"]
    net = design["net"]
    items = [f"Only the {net} net was analysed.",
             f"The limits are direct-current averages at {stored['temperature_c']:g} °C.",
             f"Vias are read {stored['via_basis']}."]
    supply = ("Currents come from PDNSim (the OpenROAD power-grid analysis tool) and its model of where power enters"
              + ("." if design.get("supply") == "design" else f" (here a what-if layout: {design.get('supply')})."))
    if any(n["supply_points"] for n in stored["not_compared"]):
        supply += (f" Every {TOP_LAYER} node is a supply point in it, so every {report['cut']} current reflects that model as "
                   "much as the design.")
    items.append(supply)
    default = design.get("activity_scale") == 1 and not design.get("activity_command")
    items.append("Cell switching is the tool's default activity, not simulated activity." if default
                 else f"Switching activity was changed (scale {design.get('activity_scale')}).")
    library = stored["library_temperature_c"]
    items.append("The temperature of the cell library is not identified from this folder." if library is None
                 else f"Power comes from the cell library at {library:g} °C.")
    if stored["top"]:
        worst = stored["top"][0]
        unit = next(u for u in report["units"] if u["id"] == worst["id"])
        items.append(f"The most stressed unit, {_name(unit)}, " + (
            "was matched to the tool's report by the fallback rule (neither end of its report row is at the via)."
            if worst["offset_match"] else "was matched to the tool's report by the normal rule."))
    a2 = next((c for c in report["checks"] if c["id"] == "A2"), None)
    status = None if a2 is None else a2["passed"]
    items.append("The current balance check (do via currents add up to the supply current) "
                 + {True: "passed.", False: "did not pass.", None: "was not computed for this run."}[status])
    return items


def _box(report: dict) -> str:
    return ("<div class='callout'><p>Advice only: nothing was changed or checked</p><p>Every recommendation on this page is "
            "untested. This is not signoff. The figures hold only under these conditions:</p>"
            + _list(_conditions(report)) + "</div>")


def _summary(report: dict) -> str:
    stored, units, near = report["stored"], report["units"], report["near"]
    worst = units[0]
    n_near = sum(u["usage"] >= near for u in units)
    n_over = sum(u["usage"] > 1 for u in units)
    hot = next((d for d in stored["derated"] if d["t_c"] == 105), None)
    sentences = [
        f"Design {report['design']['name']}, run {report['design']['tag']}.",
        "Words used here: a strap is a wide stripe of power metal; a rail is the narrow met1 stripe that feeds the cells; a via "
        "is a vertical link between two metal layers; a cut is one of the small metal plugs a via is made of. Usage is a "
        "unit's current divided by the current the technology file allows it.",
        f"The highest usage is {_percent(worst['usage'])}, on {_name(worst)} ({'-'.join(worst['metals'])} {worst['kind']}).",
        f"{n_near} of {len(units)} compared units are at or above the near line of {near * 100:g}% of their limit; {n_over} "
        "are over their limit.",
    ]
    if hot is None:
        sentences.append("The ranking holds no estimate for 105 °C.")
    else:
        sentences.append(f"ESTIMATE, not part of the technology file: at 105 °C, scaling the limit with Black's equation, the "
                         f"highest usage would be {_percent(hot['lowest'])} to {_percent(hot['highest'])}.")
    if report["failing"]:
        sentences.append("Before any change: " + " ".join(report["failing"]))
    if report["groups"]["other"]:
        sentences.append(f"{len(report['groups']['other'])} units at or above the near line fit none of the groups below and get "
                         f"no advice; they are listed in {JSON_NAME}.")
    rows = []
    for key, title in GROUP_NAMES.items():
        members = report["groups"][key]
        usage = f"{_percent(members[0]['usage'])} ({_name(members[0])})" if members else "no units"
        if not members:
            depends = "—"
        elif key == "E1":
            depends = "the supply model; where the load sits"
        elif key == "E2":
            depends = "whether the via limit is per cut or per whole via"
        else:
            depends = "temperature; switching activity"
        rows.append([f"{key}: {title}", len(members), usage, _hot_text(report, members[0]["usage"]) if members else "no units",
                     depends])
    return ("<h2>Summary</h2>" + _para(*sentences)
            + _table("summary", ["Group", "Units", "Highest usage", "Highest usage at 105 °C (estimate)", "Most sensitive to"],
                     rows))


def _fix_block(evidence: list, direct: list, fallback: list, direction: str, side_effects: str, confidence: str) -> str:
    return ("<h4>What was measured</h4>" + _list(evidence)
            + "<h4>Direct fixes</h4>" + _list(f"Untested: {t}" for t in direct)
            + "<h4>Fallback</h4>" + _list(f"Untested: {t}" for t in fallback)
            + _para(f"Expected direction: {direction}", f"Possible side effects: {side_effects}", f"Confidence: {confidence}"))


SIDE_EFFECTS = ("fewer tracks left for signal routing, stricter spacing rules next to wider metal, metal density limits, new DRC "
                "errors and changed timing.")


def _unit_rows(members: list) -> list:
    rows = []
    for u in members:
        widths = ", ".join(f"{metal} {'not found' if w is None else f'{w:.3g}'}" for metal, w in u["strap_width_um"].items())
        offset = u["offset_match"] if u["offset_match"] == NOT_RECORDED else "yes" if u["offset_match"] else "no"
        rows.append([_name(u), u["kind"], "-".join(u["metals"]), u["cut"] or "—", f"{u['current_a'] * 1000:.4g}",
                     u["n_cuts"] or "—", _percent(u["usage"]), offset, widths])
    return rows


UNIT_HEAD = ["Unit and place", "Kind", "Metal layers", "Cut layer", "Current (mA)", "Cuts", "Usage", "Fallback match",
             "Wire widths (um)"]


def _spread_text(members: list, counts: dict, all_counts: dict, strap: str) -> str:
    per_strap = [counts.get(position, 0) for position in all_counts]
    return (f"These {len(members)} vias sit on {len(counts)} of the {len(all_counts)} {strap} that have top-layer vias; one holds "
            f"between {min(per_strap)} and {max(per_strap)} of them, and an even spread would be "
            f"{len(members) / len(all_counts):.1f} each.")


def _chance_text(found: dict, strap: str) -> str:
    text = (f"The busiest {strap} holds {found['observed_max']} of these vias. Picking {found['n']} of the {found['n_vias']} top-layer "
            f"vias at random ({CHANCE_DRAWS} draws, fixed seed), the busiest {strap} holds {found['median']:g} in the middle draw and "
            f"{found['p95']} or fewer in at least 95% of draws. ")
    if found["observed_max"] <= found["p95"]:
        return text + f"The observed {found['observed_max']} is within what chance gives, so it does not show that load is concentrated."
    return text + (f"The observed {found['observed_max']} is more than chance usually gives. A guess, not measured: cells near it "
                   "may draw more current.")


def _caveats(report: dict, width: float) -> list:
    facts = report["facts"]
    out = []
    wide = facts["wide_spacing"]
    if wide and width > wide[0]:
        out.append(f"A {STRAP_LAYER} strap of {width:g} um is wider than the technology file's {wide[0]:g} um wide-metal threshold, "
                   f"above which {STRAP_LAYER} spacing rises from {wide[2]:g} to {wide[1]:g} um ({facts['tlef']}, lines "
                   f"{facts['strap_lines']}).")
    if facts["top_routes_signals"]:
        out.append(f"{TOP_LAYER} is also a signal routing layer ({facts['top_routes_signals']} sets it as the highest one), so wider "
                   f"{TOP_LAYER} straps leave less room for signals.")
    if math.isclose(width, ONE_OFF_WIDTH_UM):
        out.append(f"Widening {STRAP_LAYER} also adds cuts to the via stacks under it (one-off check: {ONE_OFF_STACKS}), which "
                   "changes the E2 figures.")
    out.append("DRC (design rule checking) of a changed grid was not checked.")
    return out


def _e1(report: dict) -> str:
    members, rule, cut = report["groups"]["E1"], report["rule"], report["cut"]
    heading = f"<h3>E1: {esc(GROUP_NAMES['E1'])}</h3>"
    if not members:
        top = _worst(report, "via", cut)
        text = "No top-layer via was compared." if top is None else (
            f"None. The highest {cut} usage is {_percent(top['usage'])} ({_name(top)}).")
        return heading + _para(text)
    facts = report["facts"]
    width = min_width(2, rule["width"], rule["spacing"], max(rule["enc_below"], rule["enc_above"]))
    confirmed = ("the cut counts were confirmed by building the grid on aes in a one-off check" if math.isclose(width, ONE_OFF_WIDTH_UM)
                 else "computed from the rule and not tried with the grid builder")
    shapes = Counter((u["n_cuts"], u["strap_width_um"].get(STRAP_LAYER), u["strap_width_um"].get(TOP_LAYER),
                      cuts_that_fit(u, rule)) for u in members)
    evidence = [f"{len(members)} vias, usage {_percent(members[-1]['usage'])} to {_percent(members[0]['usage'])}; the highest is "
                f"{_name(members[0])}."]
    for (n_cuts, lower, upper, fit), count in shapes.items():
        if fit is None:
            evidence.append(f"Cuts per via: {n_cuts}; a strap above or below was not found (vias like this: {count}).")
        else:
            evidence.append(f"Cuts per via: {n_cuts}, where a {STRAP_LAYER} strap {lower:.3g} um wide crosses a {TOP_LAYER} "
                            f"strap {upper:.3g} um wide; the rule allows {fit[0]} x {fit[1]} = {fit[0] * fit[1]} there (vias like this: {count}).")
    evidence.append(
        f"Rule for {cut} in {facts['tlef']} (lines {facts['cut_lines']}): cut {rule['width']:g} um square, {rule['spacing']:g} um "
        f"between cuts (centres {rule['width'] + rule['spacing']:g} um apart), metal overhang {rule['enc_below']:g} um on "
        f"{STRAP_LAYER} and {rule['enc_above']:g} um on {TOP_LAYER}. The via rules {', '.join(facts['rules']) or 'not found'} "
        "give the same numbers. The grid builder needs both overhangs to fit inside the crossing of the two straps, so the larger "
        "one limits both straps (found by building the grid on aes in a one-off check, not repeated by this tool).")
    evidence.append(f"Applied to the measured strap widths, this arithmetic gives the cut count the database holds for "
                    f"{report['n_formula_matches']} of {report['n_top_vias']} top-layer vias.")
    worst = members[0]
    direct = [
        f"widen {STRAP_LAYER} to at least {width:g} um, and/or {TOP_LAYER} to at least {width:g} um, for 2 cuts per via (both: "
        f"4 cuts); {confirmed}.",
        f"place the {STRAP_LAYER} or {TOP_LAYER} straps closer together (a smaller pitch), so there are more vias to share the "
        "load. They share a fixed load only if it spreads evenly, which is an assumption.",
    ]
    direction = (
        f"usage goes down. Best case only: IF a via's current stays the same and its cuts share equally, "
        f"{2 * worst['n_cuts']} cuts would take {worst['id']} (x {worst['x']:.2f}, y {worst['y']:.2f} um) from "
        f"{_percent(worst['usage'])} to {_percent(worst['usage'] / 2)}, and {4 * worst['n_cuts']} cuts to "
        f"{_percent(worst['usage'] / 4)}. A via with less resistance may draw more current, so the real figure may be higher.")
    spread = (
        "<h4>Where these vias are</h4>"
        + _para(_spread_text(members, report["e1_columns"], report["all_columns"], f"{STRAP_LAYER} columns"),
                _spread_text(members, report["e1_rows"], report["all_rows"], f"{TOP_LAYER} rows"),
                *(_chance_text(found, strap) for found, strap in ((report["chance_columns"], f"{STRAP_LAYER} column"),
                                                                  (report["chance_rows"], f"{TOP_LAYER} row")) if found))
        + _table("e1-columns", [f"{STRAP_LAYER} column at x (um)", "E1 vias", "All top-layer vias"],
                 [[f"{x:.2f}", report["e1_columns"].get(x, 0), n] for x, n in report["all_columns"].items()])
        + _table("e1-rows", [f"{TOP_LAYER} row at y (um)", "E1 vias", "All top-layer vias"],
                 [[f"{y:.2f}", report["e1_rows"].get(y, 0), n] for y, n in report["all_rows"].items()]))
    return (heading
            + _fix_block(evidence, direct,
                         ["a guess: change placement density so that less load sits under the busiest vias."], direction,
                         SIDE_EFFECTS,
                         "the cut counts follow from the rule file; the effect on currents, design rules and timing is untested.")
            + "<h4>Caveats for widening</h4>" + _list(_caveats(report, width))
            + spread + f"<h4>Highest {min(GROUP_UNITS_SHOWN, len(members))} of {len(members)}</h4>"
            + _table("e1", UNIT_HEAD, _unit_rows(members[:GROUP_UNITS_SHOWN])))


def _e2(report: dict) -> str:
    members = report["groups"]["E2"]
    heading = f"<h3>E2: {esc(GROUP_NAMES['E2'])}</h3>"
    if not members:
        return heading + _para("None: no lower via is over its limit when the limit is read for the whole via.")
    evidence = [f"Vias within their limit read per cut but over it if the same value were the limit of the whole via: "
                f"{len(members)}."]
    for cut, count in sorted(Counter(u["cut"] for u in members).items()):
        chosen = [u for u in members if u["cut"] == cut]
        whole = max(chosen, key=lambda u: u["per_array_usage"])
        evidence.append(f"{cut}: {count}; highest per cut {_percent(chosen[0]['usage'])} ({_name(chosen[0])}); highest for "
                        f"the whole via {_percent(whole['per_array_usage'])} ({_name(whole)}).")
    evidence.append(f"Widening {STRAP_LAYER} for E1 would change these stacks too (one-off check: {ONE_OFF_STACKS}). More cuts "
                    "do not change the whole-via reading if the current stays the same.")
    return (heading
            + _fix_block(
                evidence,
                ["first confirm that the limit is meant per cut (the technology file's comment says 'mA per via').",
                 f"if it is per whole via, place the {STRAP_LAYER} straps closer together, so there are more via stacks to share "
                 "the load (shared only if the load spreads evenly, an assumption)."],
                ["a guess: change placement density so that less load sits on the busiest stacks."],
                "usage goes down with more stacks; by how much is not computed.", SIDE_EFFECTS,
                "low until the reading of the limit is confirmed.")
            + f"<h4>Highest {min(GROUP_UNITS_SHOWN, len(members))} of {len(members)}</h4>"
            + _table("e2", UNIT_HEAD, _unit_rows(members[:GROUP_UNITS_SHOWN])))


def _wire_group(report: dict, key: str, layer: str, direct: list) -> str:
    members = report["groups"][key]
    heading = f"<h3>{key}: {esc(GROUP_NAMES[key])}</h3>"
    worst = _worst(report, "wire", layer)
    if worst is None:
        return heading + _para(f"No {layer} wire was compared.")
    if not members:
        return heading + _para(f"None: this group does not apply here. The highest {layer} wire usage is "
                               f"{_percent(worst['usage'])} ({_name(worst)}), below the near line of {report['near'] * 100:g}%.")
    return (heading
            + _fix_block(
                [f"{len(members)} wires, usage {_percent(members[-1]['usage'])} to {_percent(members[0]['usage'])}; the highest "
                 f"is {_name(members[0])}."],
                direct, ["a guess: change placement density so that less load sits on the busiest wires."],
                "usage goes down; by how much is not computed.", SIDE_EFFECTS, "low: no change has been tried.")
            + _table(key.lower(), UNIT_HEAD, _unit_rows(members[:GROUP_UNITS_SHOWN])))


def _not_judged(report: dict) -> list:
    net = report["design"]["net"]
    items = []
    for n in report["stored"]["not_compared"]:
        if n["supply_points"]:
            items.append(f"Crowding at supply points: every {n['layer']} node is one, so how current enters is not modelled.")
        items.append(f"{n['layer']} {n['kind']}s: {n['reason']}.")
    items += [
        f"The other supply net: {'VSS' if net == 'VDD' else 'VDD'} was not analysed.",
        "Links from the power grid down to the cells, and metal inside cells.",
        "Alternating-current and RMS limits, and signal nets.",
        "How a changed grid would change temperature.",
    ]
    return items


def _unit_table(report: dict) -> str:
    units, near = report["units"], report["near"]
    counts = Counter((u["kind"], _layer_of(u)) for u in units)
    rows = [[layer, kind, n, sum(u["usage"] >= near for u in units if (u["kind"], _layer_of(u)) == (kind, layer))]
            for (kind, layer), n in sorted(counts.items())]
    return ("<h2>Units</h2>"
            + _table("counts", ["Metal or cut layer", "Kind", "Compared", f"At or above {near * 100:g}%"], rows)
            + _para(f"The {min(TOP_UNITS, len(units))} units with the highest usage follow; all {len(units)} are in {JSON_NAME}. "
                    f"'Fallback match' says '{NOT_RECORDED}' where the ranking does not store it.")
            + _table("units", UNIT_HEAD, _unit_rows(units[:TOP_UNITS])))


def change_commands(platform: str, design: str, tag: str) -> list:
    """The commands, run from flow/, for the changed variant and the unchanged reference."""
    config = f"DESIGN_CONFIG=./designs/{platform}/{design}/config.mk"
    out = [f"make {config} FLOW_VARIANT=em_<name> PDN_TCL=./designs/{platform}/{design}/pdn_em_<name>.tcl",
           f"make {config} FLOW_VARIANT=em_ref"]
    variants = ("em_<name>", "em_ref")
    out += [f"python3 util/ml/congestion/reliability/extract_em_segments.py --design {platform}/{design} --tag {v}" for v in variants]
    out += [f"python3 util/ml/congestion/reliability/em_ranking.py --dir util/ml/congestion/experiments/em/{platform}_{design}_{v} "
            f"--labels util/ml/congestion/data/{platform}_{design}_{tag}_thermal_labels.npz" for v in variants]
    return out


def _change_section(report: dict) -> str:
    platform, design = report["platform_design"]
    commands = "".join(f"<li><code>{esc(c)}</code></li>" for c in change_commands(platform, design, report["design"]["tag"]))
    return ("<h2>What a change would take</h2>" + _para("How the grid is set now:") + _list(report["facts"]["lines"])
            + _para(report["facts"]["override"],
                    f"First copy platforms/{platform}/pdn.tcl to designs/{platform}/{design}/pdn_em_<name>.tcl and edit the copy; "
                    "never edit files under platforms/. Only the changed run is given PDN_TCL. A changed grid means rerunning the "
                    "flow from the floorplan and power-grid steps onward.",
                    "Then, from flow/ (none of these was run). --tag picks the results/ folder of a variant. A new variant has no "
                    "temperature pattern of its own, so --labels reuses this run's; the comparison with the current limits does not "
                    "use it.")
            + f"<ol>{commands}</ol>")


def _baseline_source(report: dict) -> list:
    platform, design = report["platform_design"]
    match = report["match"]
    sentences = [f"Logs and reports were read from {report['flow_dir']}, in logs/ and reports/ under {platform}/{design}/"
                 f"{report['variant']}."]
    if match["state"] == "matches" and os.path.realpath(match["analysed_def"]) == os.path.realpath(match["baseline_def"]):
        sentences.append("That is the analysed run's own folder, so 6_final.def (the finished layout) is the same file.")
    elif match["state"] == "matches":
        sentences.append(f"Its 6_final.def (the finished layout) is byte-identical (MD5) to the analysed one, {match['analysed_def']}.")
    elif match["state"] == "differs":
        sentences.append(f"Its 6_final.def (the finished layout) differs from the analysed one, {match['analysed_def']}, so these "
                         "values are not comparable.")
    else:
        sentences.append("6_final.def (the finished layout) is missing on one side, so whether these values belong to the analysed "
                         "design is unverified.")
    sentences.append("Only the layout file was compared, not that each log was written by the run that made it.")
    if report["missing"] and report["flow_dir"] == os.path.realpath(em_core.FLOW_DIR):
        sentences.append(f"Files not found here; pass --flow-dir of the checkout that built the design (missing: "
                         f"{len(report['missing'])}).")
    elif report["missing"]:
        sentences.append(f"Files not found in the folder given by --flow-dir: {len(report['missing'])}.")
    return sentences


def _baseline_section(report: dict) -> str:
    failing = report["failing"]
    if failing:
        failing = [*failing, "For these, 'must not get worse' means no worse than the figures shown."]
    return ("<h2>Must not get worse</h2>"
            + _para("A change counts only if none of these gets worse, make finishes without error with the same routed net count, "
                    "and no unit newly goes over its limit. Unit ids change when the grid changes, so the last point can only be "
                    "judged as a count of units over their limit.",
                    f"'{UNVERIFIED}' means there is no value here: it is unknown, not passed.", *_baseline_source(report))
            + "".join(f"<p class='flag'>{esc(t)}</p>" for t in failing)
            + _table("baseline", ["Item", "Now", "Status", "Source"],
                     [[b["item"], b["value"], b["status"], b["source"]] for b in report["baseline"]]))


def build_html(report: dict) -> str:
    return "".join([
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        f"<title>Power grid current-limit advice</title><style>{STYLE}\n"
        f"#baseline td:last-child, code {{ overflow-wrap: anywhere; }} .callout ul {{ font-weight: 400; }}</style></head><body>",
        f"<h1>Power grid current-limit advice: {esc(report['design']['name'])}</h1>",
        _box(report),
        _summary(report),
        "<h2>Groups and what could be tried</h2>",
        _e1(report),
        _e2(report),
        _wire_group(report, "E3", RAIL_LAYER,
                    [f"place the {STRAP_LAYER} straps closer together, so each stretch of rail collects less current (assumes the "
                     "load spreads evenly)."]),
        _wire_group(report, "E4", STRAP_LAYER,
                    [f"widen the {STRAP_LAYER} straps.",
                     f"place the {STRAP_LAYER} straps closer together (assumes the load spreads evenly)."]),
        _unit_table(report),
        _change_section(report),
        _baseline_section(report),
        "<h2>Not judged</h2>",
        _list(_not_judged(report)),
        "</body></html>",
    ])


def build_json(report: dict) -> dict:
    return {
        "note": "Advice only: nothing was changed or checked. Every recommendation is untested.",
        "design": report["design"]["name"], "tag": report["design"]["tag"], "net": report["design"]["net"],
        "variant": report["variant"], "near_fraction": report["near"], "conditions": _conditions(report),
        "cut_layer": report["cut"], "cut_rule": report["rule"],
        "groups": {key: [u["id"] for u in members] for key, members in report["groups"].items()},
        "e1_per_met4_column_x_um": report["e1_columns"], "e1_per_met5_row_y_um": report["e1_rows"],
        "units": report["units"], "baseline": report["baseline"], "not_judged": _not_judged(report),
        "baseline_from": report["flow_dir"], "baseline_design_match": report["match"], "already_failing": report["failing"],
        "e1_chance_columns": report["chance_columns"], "e1_chance_rows": report["chance_rows"],
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, help="run folder holding ranking.json, geometry.json, meta.json and ir_report.txt")
    ap.add_argument("--out", default=None, help="output HTML file (default <dir>/advice.html)")
    ap.add_argument("--near", type=float, default=0.5, help="usage, as a fraction of the limit, from which a unit is grouped")
    ap.add_argument("--flow-dir", default=em_core.FLOW_DIR, help="the flow/ folder to read platforms, designs, logs and reports from")
    ap.add_argument("--variant", default="base", help="flow variant whose logs and reports give today's values")
    args = ap.parse_args(argv)
    if not args.near > 0:
        raise SystemExit(f"--near must be above 0 (got {args.near})")
    out = args.out or os.path.join(args.dir, "advice.html")
    if not out.endswith(".html"):
        raise SystemExit(f"--out must be an .html file (got {out})")
    json_out = os.path.join(os.path.dirname(os.path.abspath(out)), JSON_NAME)
    for path in (out, json_out):
        em_core.refuse_protected(path, "--out")
    report = advise(args.dir, args.flow_dir, args.near, args.variant)
    page = build_html(report)
    data = json.dumps(build_json(report), indent=1, allow_nan=False)
    os.makedirs(os.path.dirname(json_out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(page)
    with open(json_out, "w", encoding="utf-8") as f:
        f.write(data)
    print(f"[em] wrote {out} and {json_out}")


if __name__ == "__main__":
    main()
