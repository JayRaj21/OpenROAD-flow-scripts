"""
Solve the power-grid circuit PDNSim exports (write_pg_spice) and record the direction of the current in every via.
em.rpt lists current magnitudes only; the direction comes from here. Runs in the container (needs scipy):
  python3 em_solve.py --netlist pg.sp --dbu 2000 --out-dir DIR

Writes via_flow.csv (one line per resistor joining two layers; down_a is the current in the netlist from the upper
layer to the lower one) and solve.json. load_polarity says how the netlist writes the loads: "draw" takes current out
of the node, "inject" puts it in. PDNSim writes ground loads as draws too, so its ground netlist is a mirror image of
the physical circuit.
"""

import argparse
import csv
import json
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import em_core  # noqa: E402

NODE = re.compile(r"(?:ITerm|BPin)?Node_([^_\s]+)_(-?\d+)_(-?\d+)$")
BLOCK_PIN = "BPinNode_"  # a stub PDNSim adds for a block pin; never a via end, load layer or source layer
FLOW_HEADER = ("layer0", "x0", "y0", "layer1", "x1", "y1", "down_a", "r_ohm")


def _node(name: str) -> tuple:
    """(layer, x in DBU, y in DBU) from a node name."""
    m = NODE.match(name)
    if not m:
        raise ValueError(f"unexpected node name {name!r}")
    return m.group(1), int(m.group(2)), int(m.group(3))


def parse_pg_spice(path: str) -> dict:
    net = {"R": [], "I": {}, "V": {}}
    with open(path) as f:
        for line in f:
            t = line.split()
            if not t or t[0][0] in "*.":
                continue
            if t[0][0] == "R" and len(t) == 4 and t[3].startswith("R="):
                net["R"].append((t[1], t[2], float(t[3][2:])))
            elif t[0][0] in "IV" and len(t) == 5 and t[2:4] == ["0", "DC"]:
                if t[0][0] == "I":
                    net["I"][t[1]] = net["I"].get(t[1], 0.0) + float(t[4])
                else:
                    net["V"][t[1]] = float(t[4])
            else:
                raise ValueError(f"unexpected line in {path}: {line.strip()!r}")
    return net


def load_polarity(net: dict) -> str:
    values = net["I"].values()
    if any(a > 0 for a in values) and all(a >= 0 for a in values):
        return "draw"
    if any(a < 0 for a in values) and all(a <= 0 for a in values):
        return "inject"
    raise ValueError("the netlist's loads are absent, all zero or of both signs, so their polarity is not defined")


def solve(net: dict) -> tuple:
    """Node voltages with the sources held fixed, and the largest current imbalance at any other node (A)."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl

    nodes = {}
    for a, b, _ in net["R"]:
        for n in (a, b):
            nodes.setdefault(n, len(nodes))
    size = len(nodes)
    fixed = np.zeros(size, bool)
    volts = np.zeros(size)
    for n, v in net["V"].items():
        fixed[nodes[n]] = True
        volts[nodes[n]] = v
    rows, cols, vals = [], [], []
    for a, b, r in net["R"]:
        i, j, g = nodes[a], nodes[b], 1 / r
        rows += [i, j, i, j]
        cols += [i, j, j, i]
        vals += [g, g, -g, -g]
    matrix = sp.csr_matrix((vals, (rows, cols)), shape=(size, size))
    injected = np.zeros(size)
    for n, a in net["I"].items():
        injected[nodes[n]] -= a
    free = ~fixed
    inner = matrix[free][:, free].tocsc()
    rhs = injected[free] - matrix[free][:, fixed] @ volts[fixed]
    volts[free] = spl.spsolve(inner, rhs)
    if not np.isfinite(volts).all():
        raise ValueError("the circuit has no unique solution (a part of it may not reach any source)")
    residual = float(np.abs(inner @ volts[free] - rhs).max()) if free.any() else 0.0
    return {n: float(volts[i]) for n, i in nodes.items()}, residual


def via_flows(net: dict, v: dict, dbu: float) -> list:
    out = []
    for a, b, r in net["R"]:
        lower, upper = (a, _node(a)), (b, _node(b))
        if lower[1][0] == upper[1][0] or a.startswith(BLOCK_PIN) or b.startswith(BLOCK_PIN):
            continue
        if em_core._layer_index(lower[1][0]) > em_core._layer_index(upper[1][0]):
            lower, upper = upper, lower
        (name0, (layer0, x0, y0)), (name1, (layer1, x1, y1)) = lower, upper
        out.append({"layer0": layer0, "x0": "%.4f" % (x0 / dbu), "y0": "%.4f" % (y0 / dbu),
                    "layer1": layer1, "x1": "%.4f" % (x1 / dbu), "y1": "%.4f" % (y1 / dbu),
                    "down_a": (v[name1] - v[name0]) / r, "r_ohm": r})
    return out


def _layers(names) -> list:
    return sorted({_node(n)[0] for n in names if not n.startswith(BLOCK_PIN)})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--netlist", required=True, help="file written by write_pg_spice")
    ap.add_argument("--dbu", type=float, required=True, help="database units per um")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    started = time.monotonic()
    net = parse_pg_spice(args.netlist)
    polarity = load_polarity(net)
    v, residual = solve(net)
    with open(os.path.join(args.out_dir, "via_flow.csv"), "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(FLOW_HEADER)
        for row in via_flows(net, v, args.dbu):
            writer.writerow([row[k] for k in FLOW_HEADER[:6]] + [f"{row['down_a']:.9e}", f"{row['r_ohm']:.9e}"])
    summary = {
        "n_nodes": len(v), "n_resistors": len(net["R"]), "n_sources": len(net["V"]),
        "source_layers": _layers(net["V"]), "load_layers": _layers(net["I"]),
        "load_sum_a": abs(sum(net["I"].values())), "load_polarity": polarity, "max_kcl_residual_a": residual,
        "seconds": time.monotonic() - started,
    }
    with open(os.path.join(args.out_dir, "solve.json"), "w") as f:
        json.dump(summary, f)
    print(f"[em] solved {summary['n_nodes']} nodes in {summary['seconds']:.1f} s; loads written as {polarity}")


if __name__ == "__main__":
    main()
