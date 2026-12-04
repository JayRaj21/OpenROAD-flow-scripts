"""
Current density for every power-grid segment, from the files written by
extract_em_segments.py. Units: lengths in um, current in A, J in MA/cm^2.
(1 A/um^2 = 100 MA/cm^2.)
"""

import csv
import json
import math
import os
import re

import numpy as np

A_PER_UM2_TO_MA_PER_CM2 = 100.0
BOLTZMANN_EV = 8.617333e-5
KELVIN = 273.15
MIN_ZERO_CURRENT_A = 1e-15
ZERO_CURRENT_RELATIVE = 1e-9
PIN_LAYER = "metal1"
HOTSPOT_MIN_CELL_UM = 5.0
HOTSPOT_MIN_GRID = 8
AXIS_TOLERANCE_UM = 1e-6
ENDPOINT_TOLERANCE_UM = 0.001
VIA_TOLERANCE_UM = 0.3
SIG_TYPE = {"power": "POWER", "ground": "GROUND"}
FLOW_DIR = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
CONGESTION_DIR = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
PROTECTED = ("results", "platforms", "data", "checkpoints")
PROTECTED_DIRS = tuple(os.path.join(root, name) for root in (FLOW_DIR, CONGESTION_DIR) for name in PROTECTED)
POWER_REPORT = "power_report.txt"
IR_REPORT = "ir_report.txt"
SOURCES = "sources.txt"
VIA_FLOW = "via_flow.csv"
SOLVE_META = "solve.json"
AGREEMENT_FLOOR_A = 1e-7
MAIN_DOWN = {"power": 1, "ground": -1}
PHYSICAL_POLARITY = {"power": "draw", "ground": "inject"}
LOAD_POLARITIES = ("draw", "inject")


def read_json(path: str):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError) as e:
        raise SystemExit(f"{path} cannot be read as JSON ({type(e).__name__}: {e}); nothing was changed.") from None


def refuse_protected(out_dir: str, option: str) -> None:
    """Stop before writing into results/, platforms/, data/ or checkpoints/, wherever the tool is started from."""
    target = os.path.realpath(out_dir)
    for guarded in PROTECTED_DIRS:
        guarded = os.path.realpath(guarded)
        if os.path.commonpath([target, guarded]) == guarded:
            raise SystemExit(f"{option} {out_dir} is inside {guarded}, which this tool never writes to")


def parse_thickness(lef_path: str) -> dict:
    """Metal layer name -> thickness (um) from a tech LEF."""
    out, layer = {}, None
    with open(lef_path) as f:
        for line in f:
            m = re.match(r"\s*LAYER\s+(\S+)", line)
            if m:
                layer = m.group(1)
                continue
            m = re.match(r"\s*THICKNESS\s+([0-9.eE+-]+)", line)
            if m and layer:
                out[layer] = float(m.group(1))
    return out


def _lef_layers(lef_path: str) -> list:
    """Layer definitions of a tech LEF in file order: name, type, single-value width and DCCURRENTDENSITY lines."""
    layers, current = [], None
    with open(lef_path) as f:
        for line in f:
            # a layer definition has no semicolon; "LAYER x ;" inside a via names an existing layer
            start = re.match(r"\s*LAYER\s+(\S+)\s*(?:#.*)?$", line)
            if start:
                current = {"name": start.group(1), "type": None, "width": None, "dc": []}
                layers.append(current)
                continue
            if current is None or line.lstrip().startswith("#"):
                continue
            words = line.split()
            if words[:2] == ["END", current["name"]]:
                current = None
                continue
            kind = re.match(r"\s*TYPE\s+(\w+)\s*;", line)
            width = re.match(r"\s*WIDTH\s+([0-9.eE+-]+)\s*;", line)
            if kind:
                current["type"] = kind.group(1)
            elif width:
                current["width"] = float(width.group(1))
            elif words[:1] == ["DCCURRENTDENSITY"]:
                current["dc"].append(line.strip())
    return layers


def layer_order(lef_path: str) -> dict:
    """Routing layer name -> position from the bottom, in the order a tech LEF defines them."""
    routing = [layer["name"] for layer in _lef_layers(lef_path) if layer["type"] == "ROUTING"]
    return {name: i for i, name in enumerate(routing)}


def parse_current_limits(lef_path: str) -> dict:
    """DC average current limits of a tech LEF (single-value form only), or {} when it gives none."""
    layers = _lef_layers(lef_path)
    if not any(layer["dc"] for layer in layers):
        return {}
    wire, via, cut_width, temperatures = {}, {}, {}, set()
    cut_between, below, cut = {}, None, None
    for layer in layers:
        name = layer["name"]
        if layer["type"] == "CUT":
            cut = name
        elif layer["type"] == "ROUTING":
            if below is not None and cut is not None:
                cut_between[(below, name)] = cut
            below, cut = name, None
        for line in layer["dc"]:
            m = re.match(r"DCCURRENTDENSITY\s+AVERAGE\s+([0-9.eE+-]+)\s*;(.*)$", line)
            if not m:
                raise ValueError(f"{lef_path}: layer {name} has a DCCURRENTDENSITY form that is not a single value: {line!r}")
            if layer["type"] not in ("ROUTING", "CUT"):
                raise ValueError(f"{lef_path}: layer {name} has a current limit but is neither ROUTING nor CUT")
            unit = "mA/um" if layer["type"] == "ROUTING" else "mA per via"
            comment = m.group(2)
            temperature = re.search(r"Tj\s*=\s*([0-9.]+)\s*oC", comment)
            if unit not in comment or temperature is None:
                raise ValueError(f"{lef_path}: layer {name}: the comment must give {unit!r} and 'Tj = <T>oC': {line!r}")
            temperatures.add(float(temperature.group(1)))
            if layer["type"] == "ROUTING":
                wire[name] = float(m.group(1))
            else:
                if layer["width"] is None:
                    raise ValueError(f"{lef_path}: cut layer {name} has a current limit but no WIDTH")
                via[name] = float(m.group(1))
                cut_width[name] = layer["width"]
    if len(temperatures) != 1:
        raise ValueError(f"{lef_path}: current limits are given at different temperatures: {sorted(temperatures)}")
    return {"wire_ma_per_um": wire, "via_ma_per_cut": via, "cut_between": cut_between, "cut_width_um": cut_width,
            "temperature_c": temperatures.pop()}


def library_temperature_c(run_tcl_path: str):
    """Temperature (C) in the name of the first library a run read (..._025C_... or ..._n40C_...), or None."""
    if not os.path.exists(run_tcl_path):
        return None
    with open(run_tcl_path) as f:
        m = re.search(r"^read_liberty\s+\S*?_(n?)(\d+)C_", f.read(), re.M)
    return None if m is None else (-1 if m.group(1) else 1) * float(m.group(2))


def setrc_matches(setrc_path: str, cut_ohm: dict):
    """Whether every via resistance a setRC.tcl sets equals the database's, or None if it cannot be compared."""
    if not os.path.exists(setrc_path):
        return None
    with open(setrc_path) as f:
        found = re.findall(r"^set_layer_rc\s+-via\s+(\S+)\s+-resistance\s+(\S+)", f.read(), re.M)
    if not found:
        return None
    # setRC.tcl is in the platform library's resistance unit, kohm
    return all(layer in cut_ohm and math.isclose(cut_ohm[layer], float(value) * 1000, rel_tol=1e-6) for layer, value in found)


def load_em_rows(path: str) -> list:
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append(
                {
                    "layer0": r["Node0 Layer"], "x0": float(r["Node0 X location"]), "y0": float(r["Node0 Y location"]),
                    "layer1": r["Node1 Layer"], "x1": float(r["Node1 X location"]), "y1": float(r["Node1 Y location"]),
                    "current_a": abs(float(r["Current"])),
                }
            )
    return rows


def zero_current_threshold(total_a: float) -> float:
    """Rows below this are solver noise: 1e-9 of the total supply current, never below 1e-15 A."""
    return max(MIN_ZERO_CURRENT_A, ZERO_CURRENT_RELATIVE * total_a)


def hotspot_grid(die: list, target: int) -> int:
    """HotSpot grid size used for the thermal label; same rule as extract_thermal_labels._adaptive_hotspot_grid."""
    min_dim_um = min(die[2] - die[0], die[3] - die[1])
    return min(target, max(HOTSPOT_MIN_GRID, int(min_dim_um / HOTSPOT_MIN_CELL_UM)))


def _grid_wire(row: dict, wires_by_layer: dict):
    """(rectangle index, width) of the grid rectangle this row runs along, or None for a pin connection."""
    dx, dy = row["x1"] - row["x0"], row["y1"] - row["y0"]
    horizontal = abs(dy) < AXIS_TOLERANCE_UM and abs(dx) >= AXIS_TOLERANCE_UM
    vertical = abs(dx) < AXIS_TOLERANCE_UM and abs(dy) >= AXIS_TOLERANCE_UM
    if not (horizontal or vertical):
        return None
    t = ENDPOINT_TOLERANCE_UM
    best = None
    for idx, x0, y0, x1, y1 in wires_by_layer.get(row["layer0"], ()):
        if (x1 - x0 >= y1 - y0) != horizontal:
            continue
        if not all(x0 - t <= x <= x1 + t and y0 - t <= y <= y1 + t for x, y in ((row["x0"], row["y0"]), (row["x1"], row["y1"]))):
            continue
        width = min(x1 - x0, y1 - y0)
        if best is None or width < best[1]:
            best = (idx, width)
    return best


def _via_match(row: dict, vias: list):
    pair = sorted([row["layer0"], row["layer1"]])
    best, best_d = None, VIA_TOLERANCE_UM
    for i, v in enumerate(vias):
        if sorted(v["metals"]) != pair:
            continue
        d = min(math.hypot(v["x"] - row["x0"], v["y"] - row["y0"]), math.hypot(v["x"] - row["x1"], v["y"] - row["y1"]))
        if d <= best_d:
            best, best_d = i, d
    return best


def _offset_via_match(row: dict, vias: list, order: dict):
    """The via at the lower end's x and the upper end's y: PDNSim can move both end nodes of a via resistor off the via."""
    lower, upper = sorted((0, 1), key=lambda i: order[row[f"layer{i}"]])
    x, y = row[f"x{lower}"], row[f"y{upper}"]
    return _via_match(dict(row, x0=x, y0=y, x1=x, y1=y), vias)


def _wires_by_layer(wires: list) -> dict:
    out = {}
    for idx, (layer, x0, y0, x1, y1) in enumerate(wires):
        out.setdefault(layer, []).append((idx, x0, y0, x1, y1))
    return out


def build_segments(rows: list, geometry: dict, thickness: dict, zero_a: float = MIN_ZERO_CURRENT_A,
                   order: dict | None = None) -> dict:
    """Split rows into grid-wire and via segments, pin connections and unmatched rows.

    Rows at or below zero_a are dropped from the lists but grid rows are counted in grid_rows. Wire segments sit at the
    row midpoint, via segments at the via instance. With a layer order, a via row that no via is near may match the via at
    its lower end's x and upper end's y.
    """
    by_layer = _wires_by_layer(geometry["wires"])
    segments, pins, unmatched, duplicates = [], [], [], []
    grid_rows = {}
    claimed = set()
    n_offset = 0
    if order is not None:
        # rows that need the offset rule go last, so it never takes a via from a row that matches normally
        rows = sorted(rows, key=lambda r: r["layer0"] != r["layer1"] and _via_match(r, geometry["vias"]) is None)
    for r in rows:
        nonzero = r["current_a"] > zero_a
        mx, my = (r["x0"] + r["x1"]) / 2, (r["y0"] + r["y1"]) / 2
        if r["layer0"] == r["layer1"]:
            hit = _grid_wire(r, by_layer)
            if hit is None:
                if nonzero:
                    pins.append(r)
                continue
            counts = grid_rows.setdefault(r["layer0"], {"total": 0, "nonzero": 0})
            counts["total"] += 1
            counts["nonzero"] += nonzero
            if not nonzero:
                continue
            idx, width = hit
            t = thickness.get(r["layer0"])
            if t is None:
                unmatched.append(r)
                continue
            area, kind, name, unit, extra = width * t, "wire", r["layer0"], f"w{idx}", {}
        else:
            if not nonzero:
                continue
            idx = _via_match(r, geometry["vias"])
            offset = idx is None and order is not None
            if offset:
                idx = _offset_via_match(r, geometry["vias"], order)
            if idx is None or geometry["vias"][idx]["cut_area_um2"] <= 0:
                unmatched.append(r)
                continue
            if idx in claimed:
                duplicates.append(r)
                continue
            claimed.add(idx)
            n_offset += offset
            extra = {"offset_match": True} if offset else {}
            area, kind, width = geometry["vias"][idx]["cut_area_um2"], "via", None
            mx, my = geometry["vias"][idx]["x"], geometry["vias"][idx]["y"]
            name, unit = "-".join(sorted([r["layer0"], r["layer1"]])), f"v{idx}"
        segments.append(
            {"unit": unit, "kind": kind, "layer": name, "x": mx, "y": my, "x0": r["x0"], "y0": r["y0"], "x1": r["x1"],
             "y1": r["y1"], "length_um": math.hypot(r["x1"] - r["x0"], r["y1"] - r["y0"]), "width_um": width,
             "current_a": r["current_a"], "area_um2": area, "j_ma_cm2": r["current_a"] / area * A_PER_UM2_TO_MA_PER_CM2, **extra}
        )
    return {"segments": segments, "pin_connections": pins, "unmatched": unmatched, "duplicate_via_rows": duplicates,
            "grid_rows": grid_rows, "offset_via_rows": n_offset}


def _digits_after_point(number: str) -> int:
    mantissa = number.lower().split("e")[0]
    return len(mantissa.split(".")[1]) if "." in mantissa else 0


def read_total_power(directory: str) -> dict:
    """Total power in W: the 9-digit report_power table (power_report.txt) when present, else PDNSim's rounded line."""
    path = os.path.join(directory, POWER_REPORT)
    if os.path.exists(path):
        with open(path) as f:
            text = f.read()
        m = re.search(r"^Total\s+(?:[0-9.eE+-]+\s+){3}([0-9.eE+-]+)\s+[0-9.]+%", text, re.M)
        if not m:
            raise ValueError(f"no Total row found in {path}")
        name = POWER_REPORT
    else:
        path = os.path.join(directory, IR_REPORT)
        with open(path) as f:
            text = f.read()
        m = re.search(r"Total power\s*:\s*([0-9.eE+-]+)", text)
        if not m:
            raise ValueError(f"no Total power line found in {path}")
        name = IR_REPORT
    return {"watts": float(m.group(1)), "file": name, "digits": _digits_after_point(m.group(1))}


def total_supply_current(ir_report_path: str, supply_voltage: float | None = None, power_w: float | None = None) -> float:
    """Total power / supply voltage; the voltage comes from PDNSim's report unless given (a ground net reports 0 V)."""
    with open(ir_report_path) as f:
        text = f.read()
    power = power_w if power_w is not None else float(re.search(r"Total power\s*:\s*([0-9.eE+-]+)", text).group(1))
    volts = supply_voltage if supply_voltage is not None else float(re.search(r"Supply voltage\s*:\s*([0-9.eE+-]+)", text).group(1))
    if volts <= 0:
        raise ValueError("supply voltage is 0 V; pass the power-net voltage")
    return power / volts


def current_conservation(rows: list, total_a: float) -> list:
    """Sum of via currents between each pair of adjacent layers vs total supply current."""
    sums = {}
    for r in rows:
        if r["layer0"] != r["layer1"]:
            key = "-".join(sorted([r["layer0"], r["layer1"]]))
            sums[key] = sums.get(key, 0.0) + r["current_a"]
    return [{"pair": k, "sum_a": s, "ratio": s / total_a} for k, s in sorted(sums.items())]


def _via_key(row: dict) -> tuple:
    """The via_flow.csv key of an em.rpt via row: lower layer first, coordinates with em.rpt's four decimals."""
    ends = [(row["layer0"], "%.4f" % row["x0"], "%.4f" % row["y0"]), (row["layer1"], "%.4f" % row["x1"], "%.4f" % row["y1"])]
    ends.sort(key=lambda e: _layer_index(e[0]))
    return ends[0] + ends[1]


def load_via_flow(path: str):
    """(key -> netlist current from the upper to the lower layer, number of keys shared by several vias), or None."""
    if not os.path.exists(path):
        return None
    flow, shared = {}, set()
    with open(path) as f:
        for r in csv.DictReader(f):
            key = tuple(r[k] for k in ("layer0", "x0", "y0", "layer1", "x1", "y1"))
            if key in flow:
                shared.add(key)
            flow[key] = flow.get(key, 0.0) + float(r["down_a"])
    return flow, len(shared)


def signed_conservation(rows: list, flow: dict, total_a: float, zero_a: float, net_type: str, load_polarity: str,
                        source_layers: list, load_layers: list, order: dict | None = None):
    """Per adjacent layer pair, the signed sum of em.rpt via currents over the supply current.

    Positive is the main direction of the net (down for power, up for ground). Directions come from the solved netlist,
    reversed when the netlist writes the loads with the opposite polarity to the physical one. Rows whose direction is
    unknown widen the interval lo..hi instead of being dropped. None when the polarity is not one of LOAD_POLARITIES.
    """
    if load_polarity not in LOAD_POLARITIES:
        return None
    index = _layer_index if order is None else order.__getitem__
    physical = 1 if load_polarity == PHYSICAL_POLARITY[net_type] else -1
    toward_main = physical * MAIN_DOWN[net_type]
    pairs = {}
    for key, current in sorted((_via_key(r), r["current_a"]) for r in rows if r["layer0"] != r["layer1"]):
        p = pairs.setdefault("-".join(sorted([key[0], key[3]])), {
            "lower": index(key[0]), "net_a": 0.0, "abs_a": 0.0, "n_undetermined": 0, "undetermined_a": 0.0,
            "n_reverse": 0, "reverse_a": 0.0})
        p["abs_a"] += current
        down = flow.get(key)
        if down is None or abs(down) <= zero_a:
            p["n_undetermined"] += 1
            p["undetermined_a"] += current
            continue
        d = toward_main if down > 0 else -toward_main
        p["net_a"] += d * current
        if d < 0:
            p["n_reverse"] += 1
            p["reverse_a"] += current
    out = []
    for name, p in sorted(pairs.items()):
        lower, net, unknown = p["lower"], p["net_a"], p["undetermined_a"]
        out.append({
            "pair": name, "net_a": net, "ratio": net / total_a, "lo": (net - unknown) / total_a, "hi": (net + unknown) / total_a,
            "n_undetermined": p["n_undetermined"], "undetermined_a": unknown, "n_reverse": p["n_reverse"],
            "reverse_a": p["reverse_a"], "reverse_share": p["reverse_a"] / total_a, "abs_ratio": p["abs_a"] / total_a,
            "applicable": (bool(source_layers) and bool(load_layers) and all(index(s) > lower for s in source_layers)
                           and all(index(s) <= lower for s in load_layers)),
        })
    return out


def solve_agreement(rows: list, flow: dict) -> dict:
    """How far em.rpt's via currents are from the solve's, over vias above AGREEMENT_FLOOR_A."""
    listed, unmatched = {}, 0
    for r in rows:
        if r["layer0"] != r["layer1"]:
            key = _via_key(r)
            listed[key] = listed.get(key, 0.0) + r["current_a"]
            unmatched += key not in flow
    diffs = [abs(abs(flow[k]) - a) / a for k, a in listed.items() if k in flow and a > AGREEMENT_FLOOR_A]
    return {"worst_rel": max(diffs, default=None), "n_compared": len(diffs), "n_unmatched": unmatched, "floor_a": AGREEMENT_FLOOR_A}


def parse_bump(ir_report_path: str):
    """Bump pitch and size (um) from PDNSim's PSM-0073 line, or None if it is not reported."""
    with open(ir_report_path) as f:
        text = f.read()
    m = re.search(
        r"PSM-0073\][^\n]*x-pitch\s+([0-9.]+)um,\s*y-pitch\s+([0-9.]+)um,\s*and size\s+([0-9.]+)um", text
    )
    if not m:
        return None
    return {"x_pitch_um": float(m.group(1)), "y_pitch_um": float(m.group(2)), "size_um": float(m.group(3))}


def parse_ir_summary(ir_report_path: str):
    """Worst IR drop (V), its percentage and PDNSim's maximum current (A), or None if the file or a line is missing."""
    if not os.path.exists(ir_report_path):
        return None
    with open(ir_report_path) as f:
        text = f.read()
    number = r"\s*:\s*([0-9.eE+-]+)"
    found = [re.search(pattern + number, text) for pattern in ("Worstcase IR drop", "Percentage drop", "Maximum current")]
    if not all(found):
        return None
    return {"worst_drop_v": float(found[0].group(1)), "drop_pct": float(found[1].group(1)), "max_current_a": float(found[2].group(1))}


def parse_sources(path: str, dbu: float):
    """Supply points from the voltage-source lines of write_pg_spice (sources.txt), or None if the file is absent."""
    if not os.path.exists(path):
        return None
    by_layer, points = {}, []
    with open(path) as f:
        for line in f:
            m = re.match(r"V\d+\s+Node_([^_\s]+)_(-?\d+)_(-?\d+)\s", line)
            if not m:
                raise ValueError(f"unexpected line in {path}: {line.strip()!r}")
            by_layer[m.group(1)] = by_layer.get(m.group(1), 0) + 1
            points.append([m.group(1), int(m.group(2)) / dbu, int(m.group(3)) / dbu])
    return {"total": len(points), "by_layer": by_layer, "points_um": points}


def bump_centres(points_um: list, size_um: float) -> list:
    """Centre (um) of each cluster of supply nodes, from the [layer, x, y] points of parse_sources."""
    clusters = []
    for _, x, y in points_um:
        # a bump covers a square of the requested size: nodes under one bump differ by less than that in both x and y
        near = [c for c in clusters if any(abs(x - cx) < size_um and abs(y - cy) < size_um for cx, cy in c)]
        clusters = [c for c in clusters if c not in near] + [[(x, y)] + [p for c in near for p in c]]
    boxes = ([(min(axis) + max(axis)) / 2 for axis in zip(*c)] for c in clusters)
    return sorted(boxes)


def supply_distance(die: list, points_um: list, n: int = 41):
    """Mean and max distance (um) from an n x n grid over the die to the nearest supply node; None without nodes."""
    if not points_um:
        return None
    gx, gy = np.meshgrid(np.linspace(die[0], die[2], n), np.linspace(die[1], die[3], n))
    nodes = np.array([[x, y] for _, x, y in points_um])
    nearest = np.hypot(gx.reshape(-1, 1) - nodes[:, 0], gy.reshape(-1, 1) - nodes[:, 1]).min(axis=1)
    return {"mean_um": float(nearest.mean()), "max_um": float(nearest.max())}


def _layer_index(name: str) -> int:
    m = re.search(r"(\d+)$", name)
    return int(m.group(1)) if m else -1


def bump_site_check(geometry: dict, rows: list, points_um: list, pitch_um: float, size_um: float) -> dict:
    """Predict the supply nodes of a bump-interval-1 run and compare them with the exported ones.

    The rule is inferred from the exported circuit, not read in PDNSim's source. Sites are at pitch * (i + 1/2) in x and y with the
    centre on the die. Each top-layer strap whose rectangle overlaps a site's square gives its nodes inside the square, or else its
    one node nearest the centre. A site no strap overlaps gets the single nearest top-layer node. Top-layer nodes are the em.rpt
    (rows) end points on that layer.
    """
    x0, y0, x1, y1 = geometry["die"]
    top = max((w[0] for w in geometry["wires"]), key=_layer_index)
    nodes = sorted({(round(r[f"x{i}"], 4), round(r[f"y{i}"], 4)) for r in rows for i in (0, 1) if r[f"layer{i}"] == top})
    tol = AXIS_TOLERANCE_UM
    straps = []
    for _, ax, ay, bx, by in (w for w in geometry["wires"] if w[0] == top):
        on = [(x, y) for x, y in nodes if ax - tol <= x <= bx + tol and ay - tol <= y <= by + tol]
        if on:
            straps.append((ax, ay, bx, by, on))
    half = size_um / 2

    def centres(low, high):
        return [c for c in (pitch_um * (i + 0.5) for i in range(int(high / pitch_um) + 1)) if low <= c <= high]

    sites = [(x, y) for x in centres(x0, x1) for y in centres(y0, y1)]
    predicted, any_inside, strap_nearest, no_strap_um = set(), False, 0, []
    for cx, cy in sites if nodes else []:
        def distance(node):
            return math.hypot(node[0] - cx, node[1] - cy)

        overlapping = [on for ax, ay, bx, by, on in straps
                       if ax <= cx + half + tol and bx >= cx - half - tol and ay <= cy + half + tol and by >= cy - half - tol]
        if not overlapping:
            x, y = min(nodes, key=distance)
            predicted.add((x, y))
            no_strap_um.append(round(max(abs(x - cx), abs(y - cy)) - half, 4))
        for on in overlapping:
            inside = [(x, y) for x, y in on if abs(x - cx) <= half + tol and abs(y - cy) <= half + tol]
            if inside:
                predicted.update(inside)
                any_inside = True
            else:
                predicted.add(min(on, key=distance))
                strap_nearest += 1
    expected = {(top, x, y) for x, y in predicted}
    exported = {(layer, round(x, 4), round(y, 4)) for layer, x, y in points_um}
    return {"sites": len(sites), "confirmed": bool(expected) and expected == exported, "not_predicted": len(exported - expected),
            "not_exported": len(expected - exported), "any_inside": any_inside, "strap_nearest": strap_nearest,
            "no_strap_um": no_strap_um}


def interval_site_check(meta: dict, geometry: dict, rows: list, sources):
    """bump_site_check for a bump-interval-1 run; None for any other run, where the rule is not claimed, or without supply nodes."""
    if meta.get("bump_interval") != 1 or not sources:
        return None
    return bump_site_check(geometry, rows, sources["points_um"], meta["bump_pitch_um"], meta["bump_size_um"])


def quad_points(geometry: dict) -> list:
    """One supply point per die quadrant: the spot on the top-layer wire centre lines nearest the quadrant centre."""
    wires = geometry["wires"]
    if not wires:
        raise ValueError("geometry has no wires")
    top = max((w[0] for w in wires), key=_layer_index)
    x0, y0, x1, y1 = geometry["die"]
    w, h = x1 - x0, y1 - y0
    centres = [(x0 + w / 4, y0 + h / 4), (x0 + 3 * w / 4, y0 + h / 4), (x0 + w / 4, y0 + 3 * h / 4), (x0 + 3 * w / 4, y0 + 3 * h / 4)]
    points = []
    for cx, cy in centres:
        best, best_d = None, None
        for _, rx0, ry0, rx1, ry1 in (wire for wire in wires if wire[0] == top):
            if rx1 - rx0 >= ry1 - ry0:
                p = (min(max(cx, rx0), rx1), (ry0 + ry1) / 2)
            else:
                p = ((rx0 + rx1) / 2, min(max(cy, ry0), ry1))
            d = math.hypot(p[0] - cx, p[1] - cy)
            if best_d is None or d < best_d:
                best, best_d = p, d
        if [best[0], best[1]] not in points:
            points.append([best[0], best[1]])
    return points


def log_life(j, t_c, n, ea_ev):
    """ln of the lifetime up to a constant that is the same for every unit of one class."""
    return -n * np.log(j) + ea_ev / (BOLTZMANN_EV * (np.asarray(t_c, dtype=float) + KELVIN))


def load_pattern(npz_path: str):
    """Thermal label scaled to 0..1, and whether it was flat (then all zeros)."""
    t = np.asarray(np.load(npz_path)["thermal_map"], dtype=float)
    lo, hi = t.min(), t.max()
    if hi - lo < 1e-9:
        return np.zeros_like(t), True
    return (t - lo) / (hi - lo), False


def temperature_at(xs, ys, die, pattern, t_base_c, dt_c):
    """Temperature (C) at points: base + dt * pattern value of the 64x64 cell holding the point."""
    h, w = pattern.shape
    x0, y0, x1, y1 = die
    gx = np.clip(((np.asarray(xs, dtype=float) - x0) / (x1 - x0) * w).astype(int), 0, w - 1)
    gy = np.clip(((np.asarray(ys, dtype=float) - y0) / (y1 - y0) * h).astype(int), 0, h - 1)
    return t_base_c + dt_c * pattern[gy, gx]


def _average_ranks(a):
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind="stable")
    ranks = np.empty(len(a))
    sorted_a = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2
        i = j + 1
    return ranks


def spearman(a, b) -> float:
    """Rank correlation with average ranks for ties; nan if either side is constant."""
    ra, rb = _average_ranks(a), _average_ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def worst_overlap(score_a, score_b, frac=0.1) -> float:
    """Share of the worst ceil(frac*n) units (highest score) that both scores agree on."""
    n = len(score_a)
    k = max(1, math.ceil(frac * n))
    top_a = set(np.argsort(-np.asarray(score_a, dtype=float), kind="stable")[:k].tolist())
    top_b = set(np.argsort(-np.asarray(score_b, dtype=float), kind="stable")[:k].tolist())
    return len(top_a & top_b) / k


def via_resistance_per_cut(path: str, vias: list, order: dict) -> dict:
    """Layer pair -> [lowest, highest] resistance (ohm) of one cut, from via_flow.csv rows matched to via instances."""
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            row = {"layer0": r["layer0"], "x0": float(r["x0"]), "y0": float(r["y0"]), "layer1": r["layer1"], "x1": float(r["x1"]),
                   "y1": float(r["y1"])}
            idx = _via_match(row, vias)
            if idx is None:
                idx = _offset_via_match(row, vias, order)
            if idx is None:
                continue
            value = float(r["r_ohm"]) * vias[idx]["n_cuts"]
            pair = "-".join(sorted([r["layer0"], r["layer1"]]))
            low, high = out.get(pair, (value, value))
            out[pair] = [min(low, value), max(high, value)]
    return out


def database_via_resistance(cut_ohm: dict, vias: list, cut_between: dict, order: dict) -> dict:
    """Layer pair -> [ohm, ohm] of one cut, from the database's cut layers, for the pairs the net's vias join."""
    out = {}
    for via in vias:
        metals = tuple(sorted(via["metals"], key=order.__getitem__))
        layer = cut_between.get(metals)
        if layer in cut_ohm:
            out["-".join(metals)] = [cut_ohm[layer], cut_ohm[layer]]
    return out


def load_design(directory: str, flow_dir: str = ".") -> dict:
    meta = read_json(os.path.join(directory, "meta.json"))
    geometry = read_json(os.path.join(directory, "geometry.json"))
    net_type = meta.get("net_type", "power")
    sig_type = geometry.get("sig_type")
    if sig_type is not None and sig_type != SIG_TYPE[net_type]:
        raise ValueError(f"net {meta['net']} is {net_type} in meta.json but {sig_type} in the database")
    lef_path = os.path.join(flow_dir, meta["tech_lef"])
    thickness = parse_thickness(lef_path)
    pin_layer = meta.get("pin_layer", PIN_LAYER)
    # only platforms that name a pin layer need the LEF's order: li1 and met1 end in the same digit
    order = layer_order(lef_path) if "pin_layer" in meta else None
    rows = load_em_rows(os.path.join(directory, "em.rpt"))
    ir_path = os.path.join(directory, IR_REPORT)
    sources_path = os.path.join(directory, SOURCES)
    power = read_total_power(directory)
    total = total_supply_current(ir_path, meta.get("supply_voltage") if net_type == "ground" else None, power["watts"])
    zero_a = zero_current_threshold(total)
    built = build_segments(rows, geometry, thickness, zero_a, order)
    nonzero = sum(r["current_a"] > zero_a for r in rows)
    pins = built["pin_connections"]
    pin_sum = sum(r["current_a"] for r in pins)
    via_rows = [r for r in rows if r["layer0"] != r["layer1"] and r["current_a"] > zero_a]
    via_total = sum(r["current_a"] for r in via_rows)
    via_matched = sum(s["current_a"] for s in built["segments"] if s["kind"] == "via")
    signed, agreement, solve_meta, via_resistance = None, None, None, None
    loaded = load_via_flow(os.path.join(directory, VIA_FLOW))
    if loaded is not None:
        flow, n_multi = loaded
        solve_meta = read_json(os.path.join(directory, SOLVE_META))
        signed = signed_conservation(rows, flow, total, zero_a, net_type, solve_meta["load_polarity"],
                                     solve_meta["source_layers"], solve_meta["load_layers"], order)
        agreement = dict(solve_agreement(rows, flow), n_multi=n_multi)
        if order is not None:
            via_resistance = via_resistance_per_cut(os.path.join(directory, VIA_FLOW), geometry["vias"], order)
    sources = parse_sources(sources_path, meta["dbu"]) if os.path.exists(sources_path) else None
    limits = parse_current_limits(lef_path)
    cut_ohm = meta.get("cut_resistance_ohm")
    resistance_source, setrc_match = "PDNSim's exported circuit" if via_resistance else None, None
    if cut_ohm:
        setrc_path = os.path.join(os.path.dirname(os.path.dirname(meta["tech_lef"])), "setRC.tcl")
        setrc_match = setrc_matches(os.path.join(flow_dir, setrc_path), cut_ohm)
        if not via_resistance and limits:
            via_resistance = database_via_resistance(cut_ohm, geometry["vias"], limits["cut_between"], layer_order(lef_path))
            resistance_source = "the design database"
    return {
        "meta": meta, "geometry": geometry, "thickness": thickness, "segments": built["segments"],
        "pin_connections": pins, "unmatched": built["unmatched"], "grid_rows": built["grid_rows"],
        "total_current_a": total, "power_source": {"file": power["file"], "digits": power["digits"], "watts": power["watts"]},
        "zero_current_a": zero_a, "n_rows": len(rows), "n_nonzero": nonzero,
        "conservation": current_conservation(rows, total), "bump": parse_bump(ir_path),
        "signed_conservation": signed, "solve_agreement": agreement, "solve_meta": solve_meta,
        "sources": sources, "bump_sites": interval_site_check(meta, geometry, rows, sources),
        "ir_summary": parse_ir_summary(ir_path),
        "pin_stats": {"count": len(pins), "sum_a": pin_sum, "max_a": max((r["current_a"] for r in pins), default=0.0),
                      "max_pin_layer_a": max((r["current_a"] for r in pins if r["layer0"] == pin_layer), default=0.0)},
        "via_match": {
            "n_via_rows": len(via_rows), "matched_current_share": via_matched / via_total if via_total else 1.0,
            "duplicate_rows": len(built["duplicate_via_rows"]),
            **({} if order is None else {"offset_rows": built["offset_via_rows"]}),
        },
        "limits": limits, "pin_layer": pin_layer, "via_resistance": via_resistance,
        "via_resistance_source": resistance_source, "setrc_match": setrc_match,
        "layer_order": layer_order(lef_path) if limits else None,
        "library_temperature_c": library_temperature_c(os.path.join(directory, "run.tcl")),
    }
