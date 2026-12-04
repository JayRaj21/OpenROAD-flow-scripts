"""
Rank the power-grid (VDD) or ground-grid (VSS) wires and vias of a routed design by electromigration stress.

Wires are ranked per grid rectangle (a rail or strap is a series line, so its weakest piece counts) and vias per
via instance. Ranking is by Black's equation, relative to the first unit to fail in the same class, with a
temperature / constant sensitivity table. No lifetimes in years. The ranking uses no allowed-current limits; when the
technology file gives DC average limits (sky130hd), a separate section compares each wire and via with them.

From flow/, after extract_em_segments.py has filled the directory:
  python3 util/ml/congestion/reliability/em_ranking.py --dir util/ml/congestion/experiments/em/nangate45_gcd_base

Writes report.html and ranking.json into --dir.
"""

import argparse
import base64
import html
import io
import json
import math
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import em_core  # noqa: E402
from extract_em_segments import bump_line_matches  # noqa: E402

CONGESTION_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DT_LIST = (5, 10, 20, 40)
EA_LIST = (0.7, 0.9, 1.1)
N_LIST = (1, 2)
RATIO_CAP = 1000.0
TOP_N = 10
TINY_DIE_UM = 100.0
CONSERVATION_TOLERANCE = 0.01
VIA_AGREEMENT_LIMIT = 0.05
KIND_NAME = {"wire": "wire", "via": "via"}
KIND_PLURAL = {"wire": "wires", "via": "vias"}
TIE_RELATIVE = 1e-9
NEAR_LIMIT = 0.5
VIA_BASIS = "per cut, assuming the cuts in an array share the current equally"
CUT_SIZE_TOLERANCE = 0.01
DERATE_TEMPERATURES_C = (105, 125)
HIGH_DROP_PCT = 10  # a judgment call for when the supply is unworkable, not a physical or library limit
REVIEWED = {"nangate45/gcd", "nangate45/ibex"}
PIN_LINK_CAVEAT = (
    "the grid-to-cell-pin links are not in em.rpt, and an independent netlist solve found the largest of them carries "
    "about as much current as the largest {layer} wire piece (reviewer's one-off check: 111% on gcd, 99.9% on ibex), so "
    "cell-pin metal may be as stressed as the headline wire piece and is not ranked."
)
GRID_LINKS_NOTE = ("em.rpt does not list the links from the grid to the cells, so they are not checked and metal inside cells is not "
                   "ranked.")
OTHER_BALANCE_NOTE = (
    "em.rpt omits the links through which every load current {load} the grid, so current balance cannot be checked from em.rpt "
    "alone. No independent check of PDNSim's circuit was made for this platform."
)
A2_NOT_COMPUTED = ("this folder was extracted before the circuit solve was added; re-run extract_em_segments.py with the same "
                   "options.")
A2_LIMITS = ("This compares per layer pair totals and uses directions from PDNSim's own circuit, so it is not independent of "
             "PDNSim and does not check the supply model, pin links or wires.")
BALANCE_NOTE = (
    "em.rpt omits the grid-to-cell-pin links through which every load current {load} the grid, so current balance cannot "
    "be checked from em.rpt alone. An independent solve of PDNSim's own netlist (write_pg_spice) reproduced the listed "
    "currents within 0.1% (rows of at least 1e-7 A; on ibex 8 rows near 1e-7 A differed by up to 1.8%) and balanced at "
    "every node (reviewer's one-off check on nangate45/gcd and nangate45/ibex; of this, the tool itself repeats only the "
    "comparison of via currents, in check A2, when A2 is computed)."
)


def _pin_layer(result):
    return result.get("_pin_layer", em_core.PIN_LAYER)


def _other_platform(result):
    """True away from nangate45, where the reviewer's one-off checks and its pin-link wording do not apply."""
    return _pin_layer(result) != em_core.PIN_LAYER


def _no_pin_rows(result):
    return _other_platform(result) and result["pin_stats"]["count"] == 0


def _stub_note(result):
    stub = result.get("_stub_liberty")
    if not stub or not stub["instances"]:
        return None
    return ("Cells with no power data were given zero power for the circuit export "
            f"({stub['instances']} instances of {', '.join(stub['masters'])}). That currents and reports are unchanged by this was "
            "checked during development (byte comparison with a plain run on five sky130hd designs), not by this run.")


# one-off findings by a reviewer, true only of these designs' default runs
REVIEWER_VIA_RERUN = {"sky130hd/gcd", "sky130hd/aes"}
REVIEWER_NEGATIVE_LOADS = {"sky130hd/aes"}


def _default_run_of(result, names):
    d = result["design"]
    return d.get("name") in names and d.get("net", "VDD") == "VDD" and _scale(result) == 1 and _supply(result) == "design"


def _via_resistance_note(result):
    if not _other_platform(result):
        return None
    parts = ["No setRC file was sourced."]
    match = result.get("_setrc_match")
    if match is not None:
        parts.append(f"The design database's via resistances {'equal' if match else 'differ from'} those in the platform's setRC.tcl.")
    found = result.get("_via_resistance")
    if found:
        values = ", ".join(f"{pair} {low:.4g}" + ("" if f"{low:.4g}" == f"{high:.4g}" else f" to {high:.4g}") + " ohm"
                           for pair, (low, high) in sorted(found.items()))
        parts.append(f"Per cut, from {result['_via_resistance_source']}: {values}.")
    else:
        parts.append("Per-cut via resistances are not available in this folder.")
    if str(result["design"].get("name")).startswith("sky130hd/"):
        parts.append("The via3 (met3-met4) and via4 (met4-met5) values look low to us and were not verified.")
    if _default_run_of(result, REVIEWER_VIA_RERUN):
        parts.append("A reviewer's one-off rerun with higher via3/via4 resistance (3.41 and 0.38 ohm, values recalled and not "
                     "sourced) lowered the largest usage (59.4% to 56.9% on gcd, 74.9% to 67.5% on aes).")
    return " ".join(parts)


def _no_solve_text(result):
    """A2's detail when extraction recorded that there is no circuit solve; never a verdict."""
    signs = result.get("_load_signs") or {}
    if signs.get("negative") and signs.get("positive"):
        total = signs["positive"] + signs["negative"] + signs.get("zero", 0)
        text = ("Not computed: the circuit has a few loads with negative current as well as positive, so the solve that gives current "
                f"directions refuses it (the guard is unchanged). {signs['negative']} of {total} loads are negative.")
        if _default_run_of(result, REVIEWER_NEGATIVE_LOADS):
            text += (" A reviewer traced these to antenna-diode cells whose internal power in the platform library is negative "
                     "(cause not checked on other designs).")
    else:
        text = ("Not computed: the circuit export, or the solve that gives current directions, failed for this run; the reason is "
                "recorded in meta.json.")
    return f"{text} {_unsigned_text(result)}"


def _unsigned_text(result):
    total, current = result["design"]["total_current_a"], _words(result)["current"]
    pairs = result["conservation"]
    if pairs and all(abs(c["ratio"] - 1) <= CONSERVATION_TOLERANCE for c in pairs):
        return (f"For information only: via currents added without sign equal the {current} ({total:.4g} A) for each layer pair. "
                "This is what balance would give if no via carried current backwards, but without directions that is not shown.")
    values = ", ".join(f"{c['pair']} {c['ratio']:.4f}" for c in pairs) or "no via rows found"
    return f"For information only: via currents added without sign, over the {current}: {values}."


def _net_type(result):
    return result["design"].get("net_type", "power")


def _scale(result):
    return result["design"].get("activity_scale", 1.0)


def _words(result):
    """Words that differ between the power net (current enters the grid) and the ground net (it leaves)."""
    if _net_type(result) == "ground":
        return {"current": "ground return current", "to": "ground", "pins": "ground pins", "pin": "ground-pin", "flow": "leaves",
                "load": "enters", "grid": "ground-grid", "kind": "ground"}
    return {"current": "supply current", "to": "the supply", "pins": "power pins", "pin": "power-pin", "flow": "enters",
            "load": "leaves", "grid": "power-grid", "kind": "power"}


def _supply(result):
    return result["design"].get("supply", "design")


def _reviewed(result):
    d = result["design"]
    return d.get("name") in REVIEWED and d.get("net", "VDD") == "VDD" and _scale(result) == 1 and _supply(result) == "design"


def _not_checked(result):
    d = result["design"]
    label = f"{d.get('name', 'this design')} {d.get('net', 'VDD')}" + ("" if _scale(result) == 1 else f" at {_scale(result):g}x activity")
    label += "" if _supply(result) == "design" else f" with the {_supply(result)} what-if supply"
    return f" This was measured on VDD of nangate45 gcd and ibex only; not checked for {label}."


def pin_link_caveat(result):
    if _other_platform(result):
        return GRID_LINKS_NOTE
    return PIN_LINK_CAVEAT.format(layer=_pin_layer(result)) + ("" if _reviewed(result) else _not_checked(result))


def balance_note(result, a2_computed=False):
    if _other_platform(result):
        tail = " For this run, A2 reports the tool's own via comparison." if a2_computed else ""
        return OTHER_BALANCE_NOTE.format(load=_words(result)["load"]) + tail
    note = BALANCE_NOTE.format(load=_words(result)["load"])
    if _reviewed(result):
        return note
    d = result["design"]
    same_net = d.get("name") in REVIEWED and d.get("net", "VDD") == "VDD"
    scope = ", at default activity with the design's own supply" if same_net else ""
    tail = "; for this run, A2 reports the tool's own via comparison" if a2_computed else ""
    return f"{note} The reviewer's one-off check covered VDD of nangate45 gcd and ibex only{scope}{tail}."


def _main_direction(result):
    return "upward" if _net_type(result) == "ground" else "downward"


def via_note(result, signed):
    way = _main_direction(result)
    n_reverse = sum(p["n_reverse"] for p in signed)
    known = " whose direction is known" if any(p["n_undetermined"] for p in signed) else ""
    if n_reverse:
        text = f"Over all layer pairs, {n_reverse} vias{known} carry current against the {way} direction."
    else:
        text = f"No via{known} carries current against the {way} direction."
    return f"{text} {A2_LIMITS}"


def a2_caution(result, check):
    return (f"Caution: check A2 (signed via current through each layer pair equals the {_words(result)['current']}) failed, so the "
            f"currents here should not be trusted. {check['detail']}")


def _ground_total_note(result):
    return f" (VDD's total current, power / {result.get('_supply_voltage') or 1.1:g} V)" if _net_type(result) == "ground" else ""


def _a2_pair_text(result, p, why_not_judged):
    text = (f"{p['pair']}: signed sum {p['ratio']:.4f} (between {p['lo']:.4f} and {p['hi']:.4f}); {p['n_reverse']} vias carry "
            f"current against the {_main_direction(result)} direction, {p['reverse_share'] * 100:.2f}% of the "
            f"{_words(result)['current']}; {p['n_undetermined']} vias of unknown direction carrying {p['undetermined_a']:.3g} A")
    return text + ("" if p["applicable"] else f"; not judged, because {why_not_judged}")


def _agreement_text(agreement):
    floor, limit = f"{agreement['floor_a']:.0e} A", f"{VIA_AGREEMENT_LIMIT * 100:g}%"
    worst = agreement["worst_rel"]
    if worst is None:
        text = f"No via above {floor} could be compared with the solve, so the agreement could not be judged and this check does not pass"
    else:
        text = (f"Largest difference between em.rpt's via currents and the solve, over vias above {floor}: {worst * 100:.2f}% "
                f"(limit {limit})")
        if worst > VIA_AGREEMENT_LIMIT:
            text += ", above the limit, so this check fails"
    return f"{text}; {agreement['n_unmatched']} via rows were not found in the solve."


def _solve_unusable(result):
    """Why the folder's circuit solve cannot be used to judge this run, or None."""
    if result.get("_solve_failure"):
        return _no_solve_text(result)
    meta = result.get("_solve_meta")
    if meta is None:
        return A2_NOT_COMPUTED
    load, total = meta["load_sum_a"], result["design"]["total_current_a"]
    if abs(load / total - 1) > CONSERVATION_TOLERANCE:
        return (f"the circuit solve does not belong to this run (its loads add to {load:.4g} A, this run's supply current is "
                f"{total:.4g} A); re-extract.")
    if result.get("_signed") is None:
        return (f"the circuit solve records the load polarity as {meta['load_polarity']!r}, which is neither 'draw' nor 'inject'; "
                "re-extract.")
    return None


def _a2_check(result):
    check = {"id": "A2", "title": f"Signed via current through each layer pair equals the {_words(result)['current']}"}
    reason = _solve_unusable(result)
    if reason:
        return dict(check, passed=None, status="not computed", detail=reason)
    signed, agreement, meta = result["_signed"], result["_agreement"], result["_solve_meta"]
    why = ("this pair need not carry the whole current" if meta["source_layers"] and meta["load_layers"]
           else "the solve names no source layer or no load layer")
    judged = [p for p in signed if p["applicable"]]
    passed = (bool(judged) and all(p["lo"] >= 1 - CONSERVATION_TOLERANCE and p["hi"] <= 1 + CONSERVATION_TOLERANCE for p in judged)
              and agreement["worst_rel"] is not None and agreement["worst_rel"] <= VIA_AGREEMENT_LIMIT)
    parts = [f"{_a2_pair_text(result, p, why)}." for p in signed]
    if not judged:
        parts.append("No layer pair could be judged, which counts as a failure.")
    parts.append(f"Each signed sum is divided by the {_words(result)['current']}{_ground_total_note(result)} and must lie within "
                 f"1 +/- {CONSERVATION_TOLERANCE}.")
    parts += [_agreement_text(agreement), via_note(result, signed), power_source_sentence(result)]
    return dict(check, passed=passed, detail=" ".join(parts), pairs=signed, agreement=agreement)


def _a2u_check(result, a2):
    current = _words(result)["current"]
    signed = {p["pair"]: p for p in result.get("_signed") or []}
    parts = []
    for c in result["conservation"]:
        p = signed.get(c["pair"])
        explained = (a2["passed"] is True and p is not None and p["applicable"] and p["n_reverse"] > 0
                     and abs(p["abs_ratio"] - (1 + 2 * p["reverse_share"])) <= CONSERVATION_TOLERANCE)
        why = " (the excess is current flowing against the main direction)" if explained else ""
        parts.append(f"{c['pair']}: {c['ratio']:.4f}{why}")
    detail = ("; ".join(parts) + f" (sum of via current without sign / {current}{_ground_total_note(result)})."
              if parts else "no via rows found.")
    return {"id": "A2u", "title": f"Via currents added without sign, over the {current} (information only)", "passed": None,
            "status": "info", "detail": detail}


def power_source_sentence(result):
    src = result["design"]["power_source"]
    return f"A2 uses the total power from {src['file']} ({src['digits']} digits after the decimal point)."


def _activity_text(result):
    s = _scale(result)
    if s == 1:
        return "default switching activity"
    command = result["design"].get("activity_command")
    return (f"input-port switching activity set to {s:g}x the default" + (f" ({command})" if command else "")
            + "; clock activity and leakage are unchanged")


def _tie_key(design, kind, unit):
    idx = int(unit[1:])
    if kind == "wire":
        layer, x0, y0, _, _ = design["geometry"]["wires"][idx]
        return (layer, x0, y0)
    v = design["geometry"]["vias"][idx]
    return ("-".join(sorted(v["metals"])), v["x"], v["y"])


def _class_data(design, kind):
    segs = [s for s in design["segments"] if s["kind"] == kind]
    if not segs:
        return None
    ids = sorted({s["unit"] for s in segs}, key=lambda u: _tie_key(design, kind, u))
    index = {u: i for i, u in enumerate(ids)}
    uidx = np.array([index[s["unit"]] for s in segs])
    worst = {}
    for k, s in enumerate(segs):
        i = index[s["unit"]]
        if i not in worst or s["j_ma_cm2"] > segs[worst[i]]["j_ma_cm2"]:
            worst[i] = k
    return {
        "ids": ids, "segs": segs, "uidx": uidx, "worst": [worst[i] for i in range(len(ids))],
        "j": np.array([s["j_ma_cm2"] for s in segs]), "x": np.array([s["x"] for s in segs]),
        "y": np.array([s["y"] for s in segs]),
    }


def _unit_min(values, uidx, n_units):
    out = np.full(n_units, np.inf)
    np.minimum.at(out, uidx, values)
    return out


def _capped(log_l):
    return np.minimum(np.exp(log_l - log_l.min()), RATIO_CAP)


def _round(a, digits=4):
    return [float(f"{v:.{digits}g}") for v in a]


def _scenario(design, data, pattern, t_base, dt, ea, n, j_unit):
    if dt == 0:
        t = np.full(len(data["j"]), float(t_base))
        log_l_seg = -np.log(data["j"])
    else:
        t = em_core.temperature_at(data["x"], data["y"], design["geometry"]["die"], pattern, t_base, dt)
        log_l_seg = em_core.log_life(data["j"], t, n, ea)
    log_l = _unit_min(log_l_seg, data["uidx"], len(data["ids"]))
    rho = em_core.spearman(j_unit, -log_l)
    return {
        "spearman": None if math.isnan(rho) else rho,
        "overlap": em_core.worst_overlap(j_unit, -log_l),
        "worst_id": data["ids"][int(np.argmin(log_l))],
        "t_min_c": float(t.min()), "t_max_c": float(t.max()),
        "ratios": _round(_capped(log_l)),
    }


def _unit_rows(design, kind, data):
    total = design["total_current_a"]
    j_unit = np.array([data["segs"][k]["j_ma_cm2"] for k in data["worst"]])
    order = np.argsort(-j_unit, kind="stable")
    j_min_ratio = {n: np.minimum((j_unit.max() / j_unit) ** n, RATIO_CAP) for n in N_LIST}
    count = np.bincount(data["uidx"], minlength=len(data["ids"]))
    rows = []
    for rank_pos, i in enumerate(order):
        s = data["segs"][data["worst"][i]]
        rows.append(
            {
                "id": data["ids"][i], "kind": kind, "layer": s["layer"], "rank": rank_pos + 1, "x": s["x"], "y": s["y"],
                "j_ma_cm2": s["j_ma_cm2"], "current_a": s["current_a"], "share": s["current_a"] / total,
                "ratio_n1": float(j_min_ratio[1][i]), "ratio_n2": float(j_min_ratio[2][i]),
                "width_um": s["width_um"], "length_um": s["length_um"], "n_segments": int(count[i]),
            }
        )
    return rows, order, j_unit


def _layer_summary(design):
    out = {}
    for s in design["segments"]:
        e = out.setdefault((s["kind"], s["layer"]), {"kind": s["kind"], "layer": s["layer"], "count": 0, "max_j": 0.0, "sum_a": 0.0})
        e["count"] += 1
        e["max_j"] = max(e["max_j"], s["j_ma_cm2"])
        e["sum_a"] += s["current_a"]
    return [out[k] for k in sorted(out, key=lambda k: (k[0] != "wire", k[1]))]


def _layer_number(name):
    m = re.search(r"(\d+)$", name)
    return int(m.group(1)) if m else -1


def _overlaps(a, b):
    return a[1] < b[3] and b[1] < a[3] and a[2] < b[4] and b[2] < a[4]


def supply_pins(geometry, top):
    """The net's own block pins, and how many top-layer wire rectangles overlap one of their top-layer shapes."""
    pins = [{"name": p["name"], "n_shapes": len(p["shapes"]), "n_top_shapes": sum(s[0] == top for s in p["shapes"])}
            for p in geometry["pins"]]
    shapes = [s for p in geometry["pins"] for s in p["shapes"] if s[0] == top]
    wires = [w for w in geometry["wires"] if w[0] == top]
    return {"pins": pins, "n_top_wires": len(wires), "n_top_wires_overlapped": sum(any(_overlaps(w, s) for s in shapes) for w in wires)}


def _piece_usage(design, limits, seg):
    """(limit layer, number of cuts, usage) of one wire piece or via, or the reason it has no comparable limit."""
    if seg["kind"] == "wire":
        layer, n_cuts = seg["layer"], None
        limit = limits["wire_ma_per_um"].get(layer)
        if limit is None:
            return f"the technology file gives no current limit for {layer}"
        allowed_ma = seg["width_um"] * limit
    else:
        via = design["geometry"]["vias"][int(seg["unit"][1:])]
        metals = sorted(via["metals"], key=design["layer_order"].__getitem__)
        layer, n_cuts = limits["cut_between"].get(tuple(metals)), via["n_cuts"]
        limit = limits["via_ma_per_cut"].get(layer)
        if limit is None:
            return f"the technology file gives no current limit for the cuts between {' and '.join(metals)}"
        area, minimum = via["cut_area_um2"] / n_cuts, limits["cut_width_um"][layer] ** 2
        if abs(area / minimum - 1) > CUT_SIZE_TOLERANCE:
            return f"a {layer} cut of {area:.4g} um² is not the minimum size ({minimum:.4g} um²) the per-cut limit is for"
        allowed_ma = n_cuts * limit
    # rounded so that a current exactly at the limit is not counted as over it through floating-point error
    return layer, n_cuts, round(seg["current_a"] * 1000 / allowed_ma, 9)


def _supply_covers_top(design, top):
    """Whether the net's own pins make every node of the top layer a supply point (and that layer so carries no current)."""
    grid = design["grid_rows"].get(top)
    pins = supply_pins(design["geometry"], top)
    return (design["bump"] is None and design["meta"].get("supply", "design") == "design" and grid is not None
            and grid["total"] > 0 and grid["nonzero"] == 0 and pins["n_top_wires"] > 0
            and pins["n_top_wires_overlapped"] == pins["n_top_wires"])


def _not_compared(design, limits, per_layer):
    """Metal and cut layers of the technology file with nothing compared, and why."""
    compared = {(p["kind"], p["layer"]) for p in per_layer}
    top = max(design["grid_rows"], key=_layer_number, default=None)
    out = []
    for layer in sorted({metal for pair in limits["cut_between"] for metal in pair}, key=design["layer_order"].__getitem__):
        if ("wire", layer) in compared:
            continue
        grid = design["grid_rows"].get(layer)
        supply = layer == top and _supply_covers_top(design, top)
        if supply:
            reason = "no current along it, because every node on it is a supply point"
        elif layer not in limits["wire_ma_per_um"]:
            reason = "the technology file gives no limit for it"
        elif grid and grid["total"] and not grid["nonzero"]:
            reason = "no current along it in em.rpt"
        else:
            reason = "no grid wire on it was compared"
        out.append({"layer": layer, "kind": "wire", "reason": reason, "supply_points": supply})
    for layer in limits["cut_between"].values():
        if ("via", layer) not in compared:
            out.append({"layer": layer, "kind": "via", "reason": "no via of this cut layer was compared", "supply_points": False})
    return out


def _per_array(limits, units):
    """Vias if the per-via value were the limit of a whole via instance instead of each cut; None without compared vias."""
    usage = [(round(u["current_a"] * 1000 / limits["via_ma_per_cut"][u["layer"]], 9), u["id"]) for u in units if u["kind"] == "via"]
    if not usage:
        return None
    worst, unit = max(usage, key=lambda p: p[0])
    return {"n_over": sum(value > 1 for value, _ in usage), "max_usage": worst, "worst_id": unit}


def _derate_factor(t_c, limit_t_c, ea_ev, n):
    """Black's equation at equal lifetime: the allowed current density at t_c over that at limit_t_c (below 1 when hotter)."""
    return math.exp(ea_ev / (n * em_core.BOLTZMANN_EV) * (1 / (t_c + em_core.KELVIN) - 1 / (limit_t_c + em_core.KELVIN)))


def _derated(limit_t_c, units):
    """The largest usage at hotter temperatures with the limit derated; an estimate, not part of the technology file."""
    if not units:
        return []
    out = []
    for t_c in DERATE_TEMPERATURES_C:
        usage = [units[0]["usage"] / _derate_factor(t_c, limit_t_c, ea, n) for ea in EA_LIST for n in N_LIST]
        out.append({"t_c": t_c, "lowest": min(usage), "highest": max(usage), "n_over": sum(u > 1 for u in usage),
                    "n_combinations": len(usage)})
    return out


def limit_usage(design):
    """Current over the technology file's DC average limit for every ranked wire and via, or None without limits."""
    limits = design.get("limits")
    if not limits:
        return None
    units, undefined = {}, {}
    for kind in ("wire", "via"):
        data = _class_data(design, kind)
        if data is None:
            continue
        j_rank = {u["id"]: u["rank"] for u in _unit_rows(design, kind, data)[0]}
        for seg in data["segs"]:
            found = _piece_usage(design, limits, seg)
            if isinstance(found, str):
                undefined[seg["unit"]] = found
                continue
            layer, n_cuts, usage = found
            if seg["unit"] not in units or usage > units[seg["unit"]]["usage"]:
                units[seg["unit"]] = {
                    "id": seg["unit"], "kind": kind, "layer": layer, "usage": usage, "current_a": seg["current_a"],
                    "width_um": seg["width_um"], "n_cuts": n_cuts, "j_ma_cm2": seg["j_ma_cm2"], "j_rank": j_rank[seg["unit"]],
                    "offset_match": seg.get("offset_match", False),
                }
    ordered = sorted(units.values(), key=lambda u: -u["usage"])
    per_layer = []
    for kind, table, unit_name in (("wire", limits["wire_ma_per_um"], "mA/um"), ("via", limits["via_ma_per_cut"], "mA per cut")):
        for layer, limit in table.items():
            chosen = [u for u in ordered if u["kind"] == kind and u["layer"] == layer]
            if not chosen:
                continue
            per_layer.append({
                "layer": layer, "kind": kind, "limit": limit, "unit": unit_name, "n_units": len(chosen),
                "max_usage": chosen[0]["usage"], "n_over": sum(u["usage"] > 1 for u in chosen),
                "n_near": sum(NEAR_LIMIT <= u["usage"] <= 1 for u in chosen), "worst_id": chosen[0]["id"],
            })
    metals = dict.fromkeys(metal for pair in limits["cut_between"] for metal in pair)
    return {
        "source": design["meta"]["tech_lef"], "temperature_c": limits["temperature_c"], "near_fraction": NEAR_LIMIT,
        "via_basis": VIA_BASIS, "per_layer": per_layer, "top": ordered[:TOP_N],
        "undefined": [{"id": unit, "reason": reason} for unit, reason in undefined.items()],
        "no_limit_layers": [metal for metal in metals if metal not in limits["wire_ma_per_um"]],
        "not_compared": _not_compared(design, limits, per_layer),
        "per_array": _per_array(limits, ordered),
        "derated": _derated(limits["temperature_c"], ordered),
        "library_temperature_c": design.get("library_temperature_c"),
    }


def rank(design, pattern, t_base=105, flat=False):
    classes, units, scenarios = {}, [], []
    for kind in ("wire", "via"):
        data = _class_data(design, kind)
        if data is None:
            continue
        rows, order, j_unit = _unit_rows(design, kind, data)
        classes[kind] = {"data": data, "rows": rows, "order": order, "j_unit": j_unit}
        units.extend(rows)
    grid = [(0, None, None)] + [(dt, ea, n) for dt in DT_LIST for ea in EA_LIST for n in N_LIST]
    for dt, ea, n in grid:
        sc = {"dt_c": dt, "ea_ev": ea, "n": n, "classes": {}}
        for kind, c in classes.items():
            sc["classes"][kind] = _scenario(design, c["data"], pattern, t_base, dt, ea, n, c["j_unit"])
        scenarios.append(sc)
    for sc in scenarios:
        for kind, r in sc["classes"].items():
            r["changed"] = r["worst_id"] != scenarios[0]["classes"][kind]["worst_id"]
    ir = design["meta"]
    top_layer = max(design["grid_rows"], key=_layer_number, default=None)
    result = {
        "design": {
            "name": ir["design"], "tag": ir["tag"], "net": ir["net"], "die_um": design["geometry"]["die"],
            "n_rows": design["n_rows"], "n_nonzero_rows": design["n_nonzero"], "total_current_a": design["total_current_a"],
            "n_segments": len(design["segments"]), "n_unmatched_rows": len(design["unmatched"]),
            "net_type": ir.get("net_type", "power"), "activity_scale": ir.get("activity_scale", 1.0),
            "supply": ir.get("supply", "design"), "pins_removed": ir.get("pins_removed"), "vsrc_points_um": ir.get("vsrc_points_um"),
            "activity_command": ir.get("activity_command"), "power_source": design["power_source"],
        },
        "assumptions": {
            "t_base_c": t_base, "dt_c": list(DT_LIST), "ea_ev": list(EA_LIST), "n": list(N_LIST), "bump": design["bump"],
            "sources": design.get("sources"), "ir_summary": design.get("ir_summary"),
            "label_flat": flat, "pattern_cells": list(pattern.shape),
            "zero_current_a": design["zero_current_a"],
            "hotspot_grid": em_core.hotspot_grid(design["geometry"]["die"], pattern.shape[0]),
            "top_layer": top_layer, "supply_pins": supply_pins(design["geometry"], top_layer),
        },
        "pin_stats": design["pin_stats"],
        "pin_count_share": design["pin_stats"]["count"] / design["n_nonzero"] if design["n_nonzero"] else 0.0,
        "pin_current_share": design["pin_stats"]["sum_a"] / design["total_current_a"],
        "via_match": design["via_match"],
        "conservation": design["conservation"],
        "_signed": design.get("signed_conservation"),
        "_agreement": design.get("solve_agreement"),
        "_solve_meta": design.get("solve_meta"),
        "grid_rows": design["grid_rows"],
        "layers": _layer_summary(design),
        "max_wire_pin_layer_a": max(
            (s["current_a"] for s in design["segments"]
             if s["kind"] == "wire" and s["layer"] == design.get("pin_layer", em_core.PIN_LAYER)), default=0.0
        ),
        "_pin_layer": design.get("pin_layer", em_core.PIN_LAYER),
        "_supply_voltage": ir.get("supply_voltage"),
        "_stub_liberty": ir.get("stub_liberty"),
        "_solve_failure": ir.get("solve_failure"),
        "_via_resistance": design.get("via_resistance"),
        "_via_resistance_source": design.get("via_resistance_source"),
        "_setrc_match": design.get("setrc_match"),
        "_load_signs": ir.get("load_signs"),
        "classes": list(classes),
        "units": units,
        "scenarios": scenarios,
        "_segments": [
            [s["x"], s["y"], s["x"], s["y"], s["j_ma_cm2"], s["kind"]] if s["kind"] == "via"
            else [s["x0"], s["y0"], s["x1"], s["y1"], s["j_ma_cm2"], s["kind"]]
            for s in design["segments"]
        ],
    }
    if _supply(result) == "bumps":
        result["design"].update(bump_pitch_um=ir["bump_pitch_um"], bump_size_um=ir["bump_size_um"])
        result["assumptions"]["bump_reported"] = ir.get("bump_reported")
        if "bump_interval" in ir:
            result["design"]["bump_interval"] = ir["bump_interval"]
            result["assumptions"]["bump_sites"] = design.get("bump_sites")
    usage = limit_usage(design)
    if usage is not None:
        result["limits"] = usage
    result["checks"] = build_checks(result)
    result["answers"] = build_answers(result)
    return result


def _pin_ratio(result):
    """Largest pin link over the largest ranked wire piece, both on the pin layer; None without such a piece."""
    if _no_pin_rows(result):
        return None
    wire = result["max_wire_pin_layer_a"]
    return result["pin_stats"]["max_pin_layer_a"] / wire if wire > 0 else None


def build_checks(result):
    vm, ps, d = result["via_match"], result["pin_stats"], result["design"]
    w = _words(result)
    ratio = _pin_ratio(result)
    layer = _pin_layer(result)
    n_rows = d["n_nonzero_rows"]
    matched = (n_rows - ps["count"] - d["n_unmatched_rows"]) / n_rows if n_rows else 1.0
    pin_share = ps["count"] / n_rows if n_rows else 0.0
    checks = [
        {
            "id": "A1a", "title": "Via currents matched to via instances",
            "passed": vm["matched_current_share"] >= 0.99 and vm["duplicate_rows"] == 0,
            "detail": f"{vm['matched_current_share'] * 100:.2f}% of summed via-row current matched (need at least 99%); "
            f"{vm['duplicate_rows']} duplicate claims (need 0).",
        },
        {
            "id": "A1b", "title": f"No pin link carries more current than the busiest ranked {layer} wire piece",
            "passed": None if ratio is None else ratio <= 1,
            "detail": f"largest pin link {ps['max_pin_layer_a']:.4g} A; largest ranked {layer} wire piece "
            f"{result['max_wire_pin_layer_a']:.4g} A; ratio "
            + ("not defined (no ranked wire piece on that layer)." if ratio is None else f"{ratio * 100:.1f}% (need at most 100%).")
            + f" This is computed over em.rpt rows only; {pin_link_caveat(result)}",
        },
        {
            "id": "A1c", "title": "Pin connections excluded from the ranking (reported only)", "passed": None,
            "detail": f"{ps['count']} pin connections = {result['pin_count_share'] * 100:.1f}% of current-carrying rows, "
            f"summed current {ps['sum_a']:.4g} A = {result['pin_current_share'] * 100:.1f}% of the {w['current']} (pieces share "
            f"current along a path, so this is a ratio of sums, not a share of the {w['current']}); largest {ps['max_a']:.4g} A.",
        },
        {
            "id": "A1d", "title": "Planned match share (reported only)", "passed": None,
            "detail": f"The pre-registered check (at least 99% of segments matched) is "
            f"{'met' if matched >= 0.99 else 'not met'} by this definition ({matched * 100:.1f}%); it was replaced by A1a and A1b "
            f"after the data showed pin links are about {pin_share * 100:.0f}% of rows.",
        },
    ]
    if vm.get("offset_rows") is not None:
        checks[0]["detail"] += (f" {vm['offset_rows']} via rows had no via near either end and were matched at the lower end's x and "
                                "the upper end's y.")
    if _no_pin_rows(result):
        checks[1].update(title="Pin links against the busiest wire piece", status="not computed", detail=GRID_LINKS_NOTE)
        checks[2]["detail"] = "em.rpt lists no cell-pin rows for this run, so none are excluded."
    if _other_platform(result):
        checks[3].update(title="Share of current-carrying rows matched to a wire or via (reported only)",
                         detail=f"{matched * 100:.1f}%.")
    a2 = _a2_check(result)
    checks += [a2, _a2u_check(result, a2)]
    checks.append(
        {"id": "A5", "title": "Current balance (information only)", "passed": None, "status": "info",
         "detail": balance_note(result, a2["passed"] is not None)}
    )
    return checks


def _best(result, kind):
    return next((u for u in result["units"] if u["kind"] == kind and u["rank"] == 1), None)


def _sensitivity_sentence(result, kind):
    rest = [s for s in result["scenarios"] if s["dt_c"] > 0]
    same = [s for s in rest if not s["classes"][kind]["changed"]]
    changed = sorted(s["dt_c"] for s in rest if s["classes"][kind]["changed"])
    tail = f"it first changes at ΔT={changed[0]} °C." if changed else "it never changes in the tested range."
    return f"The worst {KIND_NAME[kind]} stays the same in {len(same)} of {len(rest)} temperature scenarios; {tail}"


def _top_dead(result):
    top = result["assumptions"]["top_layer"]
    g = result["grid_rows"].get(top)
    return top, g is not None and g["total"] > 0 and g["nonzero"] == 0


def _layers_text(sources):
    layers = sorted(sources["by_layer"].items())
    if len(layers) > 1:
        return ", ".join(f"{layer} ({n})" for layer, n in layers)
    return layers[0][0] if layers else "no layer"


def _sources_clause(sources):
    """Source count from PDNSim's exported circuit; empty when the run did not export it."""
    if sources is None:
        return ""
    return f"{sources['total']} nodes on {_layers_text(sources)} were supply points (counted from PDNSim's exported circuit)"


WHAT_IF_END = "This is a what-if, not a real pad or bump layout; it says nothing about which layout is right."


def _nopin_text(result):
    a, d = result["assumptions"], result["design"]
    removed = f"the design's own {d['net']} pin was removed for this run ({d.get('pins_removed') or 0} removed)"
    clause = _sources_clause(a.get("sources"))
    if a["bump"]:
        text = (f"What-if supply layout: {removed}, so PDNSim used its default bump pattern of {a['bump']['x_pitch_um']:g} um pitch "
                f"and {a['bump']['size_um']:g} um size")
        return text + (f"; {clause}." if clause else ".")
    text = f"What-if supply layout: {removed}, but PDNSim printed no bump pattern, so what it used as supply is not identified from its messages"
    return text + (f"; {clause}" if clause else "") + ". Treat this run with caution."


def _quad_text(result):
    a, d = result["assumptions"], result["design"]
    points = [[x, y] for _, x, y in a["sources"]["points_um"]] if a.get("sources") else (d.get("vsrc_points_um") or [])
    shown = "; ".join(f"({x:.2f}, {y:.2f})" for x, y in points[:6]) + (f"; and {len(points) - 6} more" if len(points) > 6 else "")
    where = f" on {_layers_text(a['sources'])}" if a.get("sources") else ""
    removed = (f"The design's own {d['net']} pin was removed ({d['pins_removed']} removed) and" if d.get("pins_removed")
               else f"The design has no {d['net']} pin, so none was removed, and")
    return (
        f"What-if, deliberately pad-limited: {len(points)} supply points at {shown} um{where}, nearest the quadrant centres. "
        f"{removed} PDNSim was given these points instead."
    )


def _reported_bump_text(line):
    x, y, size = line["x_pitch_um"], line["y_pitch_um"], line["size_um"]
    if x is None:
        return "an unreadable bump line"
    return (f"{x:g}" if x == y else f"{x:g} by {y:g}") + f"/{size:g}"


def _bumps_kept_text(sources, size, factor):
    if sources is None:
        return ""
    count = len(em_core.bump_centres(sources["points_um"], size))
    used = f"{count} bump was used" if count == 1 else f"{count} bumps were used"
    return f". PDNSim kept only some bump sites (its 'reduction factor of {factor}'), so {used}"


def _no_strap_text(distances):
    low, high = f"{min(distances):.3g}", f"{max(distances):.3g}"
    um = low if low == high else f"{low} to {high}"
    return f"({len(distances)} {'site' if len(distances) == 1 else 'sites'}, {um} um outside)"


def _site_check_text(interval, check):
    if interval != 1:
        return "Which bump sites were kept is checked only for bump interval 1, so it is not checked for this run."
    if check is None:
        return "The site check could not run, because the folder records no supply nodes."
    n = check["sites"]
    noun = "site" if n == 1 else "sites"
    head = "Bump sites are at pitch x (i + 1/2) with centres on the die"
    if not check["confirmed"]:
        return (f"{head} ({n} {noun}). The rule inferred from the exported circuit, not from PDNSim's source, does not reproduce this "
                f"run's supply-node set ({check['not_predicted']} exported nodes not predicted, {check['not_exported']} predicted nodes "
                "not exported), so it is not confirmed that every site was kept.")
    parts = []
    if check["any_inside"]:
        parts.append("nodes inside the square on each top-layer strap that overlaps it")
    if check["strap_nearest"]:
        parts.append("the strap's nearest node when none lies inside")
    if check["no_strap_um"]:
        parts.append(f"the single nearest top-layer node when no strap overlaps the square {_no_strap_text(check['no_strap_um'])}")
    return (f"{head}. PDNSim tied supply nodes to every one of them ({n} of {n} {noun}). This rule was inferred from the exported "
            f"circuit, not from PDNSim's source, and it reproduces this run's supply-node set exactly: {'; '.join(parts)}.")


def high_drop_warning(drop_pct):
    """Warning for a run whose worst IR drop is too large for its fixed loads to mean a working design; None otherwise."""
    if drop_pct is None or drop_pct <= HIGH_DROP_PCT:
        return None
    return (f"Worst IR drop here is {drop_pct:.2f}%: cells this far below supply would not run at the assumed power, and PDNSim's "
            "solve keeps the loads fixed regardless, so the currents and the ranking in this run describe an unworkable supply, "
            "not a design that could operate.")


def _bumps_text(result):
    a, d = result["assumptions"], result["design"]
    pitch, size = d["bump_pitch_um"], d["bump_size_um"]
    removed = (f"the design's own {d['net']} pin was removed ({d['pins_removed']} removed) and" if d.get("pins_removed")
               else f"the design has no {d['net']} pin, so none was removed, and")
    text = f"What-if supply layout: {removed} PDNSim was told to use bumps of {pitch:g} um pitch and {size:g} um size"
    interval = d.get("bump_interval")
    if interval is not None:
        text += f" with a bump interval of {interval}"
    lines = (a.get("bump_reported") or {}).get("lines") or []
    clause = _sources_clause(a.get("sources"))
    shown = ", ".join(dict.fromkeys(_reported_bump_text(line) for line in lines))
    if lines and all(bump_line_matches(line, pitch, size) for line in lines):
        factor = ", ".join(dict.fromkeys(line["reduction"] or "not stated" for line in lines))
        text += f"; it reported {shown} with a reduction factor of {factor}"
        if interval is None:
            text += _bumps_kept_text(a.get("sources"), size, factor)
            return text + (f"; {clause}." if clause else ".")
        text += f". {_site_check_text(interval, a.get('bump_sites'))}"
        return text + (f" {clause[0].upper()}{clause[1:]}." if clause else "")
    text += f"; it reported {shown}, which is not what was requested" if lines else "; it printed no bump pattern line"
    return text + (f"; {clause}" if clause else "") + ". Treat this run with caution."


def supply_sentence(result):
    a, die = result["assumptions"], result["design"]["die_um"]
    w, h = die[2] - die[0], die[3] - die[1]
    top, dead = _top_dead(result)
    bump = a["bump"]
    words = _words(result)
    if _supply(result) == "nopin":
        return f"{_nopin_text(result)} {WHAT_IF_END}"
    if _supply(result) == "quad":
        return f"{_quad_text(result)} {WHAT_IF_END}"
    if _supply(result) == "bumps":
        return f"{_bumps_text(result)} {WHAT_IF_END}"
    if bump and bump["size_um"] < max(w, h):
        text = f"PDNSim assumed a bump pattern of {bump['x_pitch_um']:g} um pitch and {bump['size_um']:g} um size."
        text += (f" {top} carries no current." if dead
                 else f" The bump is smaller than the die, so current {words['flow']} {top} only near the bumps.")
    elif bump:
        if dead:
            text = (
                f"PDNSim tied every {top} node to {words['to']} (consistent with a {bump['size_um']:g} um bump larger than the "
                f"die); {top} carries no current and current {words['flow']} through the vias below it."
            )
        else:
            text = f"PDNSim assumed a {bump['size_um']:g} um bump, larger than the die, so {words['to']} reaches the whole die."
    else:
        text = _pin_supply_text(result, top, dead)
    clause = _sources_clause(a.get("sources"))
    return text + (f" {clause[0].upper()}{clause[1:]}." if clause else "") + " This is PDNSim's supply model, not a real pad or bump layout."


def _pin_supply_text(result, top, dead):
    """Supply sentence when PDNSim reported no bump pattern, from the net's own pins in the geometry file."""
    sp, words, net = result["assumptions"]["supply_pins"], _words(result), result["design"]["net"]
    on_top = [p for p in sp["pins"] if p["n_top_shapes"]]
    below = f" {top} carries no current; current {words['flow']} through the vias below it." if dead else ""
    if dead and on_top:
        names = ", ".join(p["name"] for p in on_top)
        n = sum(p["n_top_shapes"] for p in on_top)
        noun, have = ("pin", "has") if len(on_top) == 1 else ("pins", "have")
        if sp["n_top_wires"] and sp["n_top_wires_overlapped"] == sp["n_top_wires"]:
            return (
                f"PDNSim used the design's own {names} {noun} as its supply. The {noun} {have} {n} shapes on {top}, which cover "
                f"the {top} straps, so every {top} node is a supply point (this is the pin definition; the tool reports a bump "
                f"pattern only when the design has no such pin).{below}"
            )
        return (
            f"PDNSim reported no bump pattern. The design's own {names} {noun} {have} pin shapes on {top} ({n}), and "
            f"{sp['n_top_wires_overlapped']} of the {sp['n_top_wires']} {top} wire rectangles overlap one of them, so which "
            f"{top} nodes are supply points is not identified from the files.{below}"
        )
    if _other_platform(result) and on_top and not dead:
        names = ", ".join(p["name"] for p in on_top)
        n = sum(p["n_top_shapes"] for p in on_top)
        unknown = "" if result["assumptions"].get("sources") else " Which nodes are its supply points is not identified from the files."
        return f"PDNSim reported no bump pattern. The design's own {names} pin has {n} shapes on {top}.{unknown}"
    text = "PDNSim reported no bump pattern, and which nodes are its supply points is not identified from the files."
    if sp["pins"]:
        text += f" The design's own {net} pin has no shapes on {top}."
    if dead:
        text += f" PDNSim ties {top} to {words['to']}.{below}"
    return text


def supply_dependence_sentence(result):
    d, ir = result["design"], result["assumptions"].get("ir_summary")
    removed = f"a what-if layout with the design's own {d.get('net', 'VDD')} pin removed"
    if _supply(result) == "bumps":
        scenario = f"{removed} and bumps at {d['bump_pitch_um']:g} um pitch"
    else:
        scenario = {"design": "the design's own supply", "nopin": removed,
                    "quad": "a what-if layout with supply points near the die quadrant centres"}[_supply(result)]
    drop = f"; worst IR drop here {ir['drop_pct']:.2f}% (from PDNSim's report)" if ir else ""
    return (
        f"Which pieces rank worst can depend on where current {_words(result)['flow']} the grid. This run uses {scenario}{drop}. How far the top "
        "wires and vias move under other what-if layouts is shown by em_compare.py when such runs exist."
    )


def resolution_sentence(result):
    a, die = result["assumptions"], result["design"]["die_um"]
    cells, n = a["pattern_cells"][0], a["hotspot_grid"]
    cell_um = min(die[2] - die[0], die[3] - die[1]) / n
    if n < cells:
        return f"The temperature pattern is HotSpot output on an {n}x{n} grid, upsampled to {cells}x{cells} (cells of about {cell_um:.1f} um)."
    return f"The temperature pattern is HotSpot output on a {n}x{n} grid (cells of about {cell_um:.1f} um)."


def _tie_group(result, kind):
    """Units tied with the top-ranked one, and the first unit with a distinct lower J (or None)."""
    units = [u for u in result["units"] if u["kind"] == kind]
    if not units:
        return [], None
    top = max(u["j_ma_cm2"] for u in units)
    cut = top * (1 - TIE_RELATIVE)
    group = [u for u in units if u["j_ma_cm2"] >= cut]
    rest = [u for u in units if u["j_ma_cm2"] < cut]
    return group, (max(rest, key=lambda u: u["j_ma_cm2"]) if rest else None)


def _changes_at_smallest_dt(result, kind):
    low = min(DT_LIST)
    return any(s["classes"][kind]["changed"] for s in result["scenarios"] if s["dt_c"] == low)


def _tie_sentences(result, kind):
    """(sentence naming the tie group or None, sentence on the margin to the next distinct unit or None)."""
    group, nxt = _tie_group(result, kind)
    if not group:
        return None, None
    main = None
    if len(group) > 1:
        places = {}
        for u in group:
            places.setdefault((u["x"], u["y"]), []).append(u["layer"])
        shown = "; ".join(f"({x:.2f}, {y:.2f}) um on {', '.join(ls)}" for (x, y), ls in list(places.items())[:3])
        more = f"; and {len(places) - 3} more places" if len(places) > 3 else ""
        what = f"a stack of {len(group)} {KIND_PLURAL[kind]}" if len(places) == 1 else f"{len(group)} {KIND_PLURAL[kind]} in {len(places)} places"
        main = f"The most stressed {KIND_PLURAL[kind]} are {what}, tied at {group[0]['j_ma_cm2']:.4g} MA/cm²: {shown}{more}."
    margin = None
    if nxt is not None and _changes_at_smallest_dt(result, kind):
        lower = (1 - nxt["j_ma_cm2"] / group[0]["j_ma_cm2"]) * 100
        margin = (
            f"The next distinct {KIND_NAME[kind]}, at ({nxt['x']:.2f}, {nxt['y']:.2f}) um, is {lower:.1f}% lower in J, "
            "so any temperature difference can swap them."
        )
    return main, margin


def build_answers(result):
    out = []
    ww, vv = _best(result, "wire"), _best(result, "via")
    ratio = _pin_ratio(result)
    layer = _pin_layer(result)
    w = _words(result)
    ir = result["assumptions"].get("ir_summary")
    warning = high_drop_warning(ir["drop_pct"] if ir else None)
    if warning:
        out.append(warning)
    for u, kind in ((ww, "wire"), (vv, "via")):
        if u is None:
            continue
        where = f"{u['layer']} at (x={u['x']:.2f}, y={u['y']:.2f}) um"
        carry = f"{u['current_a']:.4g} A ({u['share'] * 100:.2f}% of the total {w['current']})"
        main, margin = _tie_sentences(result, kind)
        if main:
            text = f"{main} Each carries {carry}."
        elif kind == "wire":
            text = f"The most stressed {w['grid']} wire piece found in the grid is on {where}: {u['j_ma_cm2']:.4g} MA/cm², carrying {carry}."
        else:
            text = f"The most stressed via is on {where}: {u['j_ma_cm2']:.4g} MA/cm², carrying {carry}."
        out.append(f"{text} {margin}" if margin else text)
    if ratio is not None:
        out.append(
            f"The largest short link inside cell {w['pin']} metal in em.rpt carries {ratio * 100:.0f}% of the current of the "
            f"largest {layer} wire piece; cell-pin metal is not ranked."
        )
    if ww and vv:
        diff = (vv["j_ma_cm2"] / ww["j_ma_cm2"] - 1) * 100
        word = "more" if diff >= 0 else "less"
        out.append(
            f"The worst via carries {abs(diff):.1f}% {word} current density than the worst wire. This compares current "
            "density only, not lifetime."
        )
    ps = result["pin_stats"]
    out.append(
        GRID_LINKS_NOTE if _no_pin_rows(result) else
        f"{ps['count']} short links inside cell {w['pin']} metal ({result['pin_count_share'] * 100:.1f}% of current-carrying rows) "
        f"are left out of the ranking; the largest carries {ps['max_a']:.4g} A. This counts em.rpt rows only: {pin_link_caveat(result)}"
    )
    if ratio is not None and ratio > 1:
        out.append(
            f"Caution: the largest pin link carries more than the busiest ranked {layer} wire piece, so the most stressed "
            "metal may be inside a cell, which this report cannot see."
        )
    for c in result["checks"]:
        if c["id"] == "A2" and c["passed"] is False:
            out.append(a2_caution(result, c))
        elif c["id"] == "A2" and c["passed"] is None and result.get("_solve_failure"):
            out.append(f"Check A2 (signed via current through each layer pair equals the {w['current']}). {c['detail']}")
        elif c["id"] == "A2" and c["passed"] is None:
            out.append(f"Check A2 (signed via current through each layer pair equals the {w['current']}) was not computed: {c['detail']}")
        elif c["id"] == "A1a" and not c["passed"]:
            out.append(f"Caution: check A1a failed, so the currents here should not be trusted. {c['detail']}")
    for layer_name, g in sorted(result["grid_rows"].items()):
        if g["total"] > 0 and g["nonzero"] == 0:
            out.append(
                f"No current flows along {layer_name}: all {g['total']} of its grid rows are below "
                f"{result['assumptions']['zero_current_a']:.2g} A."
            )
    out.append(supply_sentence(result))
    out.append(
        "Loads come from OpenROAD's power report with the design's clock constraints (6_final.sdc) and "
        f"{_activity_text(result)}; no simulated activity."
    )
    die = result["design"]["die_um"]
    across = max(die[2] - die[0], die[3] - die[1])
    if across < TINY_DIE_UM:
        out.append(
            f"This die is {across:.1f} um across, so the temperature spread across it is not measured here; the "
            f"{min(DT_LIST)} to {max(DT_LIST)} °C rows are what-if scenarios."
        )
    if result["assumptions"]["label_flat"]:
        out.append("The temperature label is flat, so every temperature scenario equals the uniform one.")
    for kind in result["classes"]:
        out.append(_sensitivity_sentence(result, kind))
    out.append("Ranking order does not depend on n at uniform temperature.")
    return out


def _status(check):
    return check.get("status") or ("reported" if check["passed"] is None else "pass" if check["passed"] else "FAIL")


def _fmt_ratio(r):
    return f">{RATIO_CAP:g}x" if r >= RATIO_CAP else f"{r:.2f}x"


def _die_map_png(result):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LogNorm

    segs = [s for s in result["_segments"] if s[4] > 0]
    die = result["design"]["die_um"]
    jmax = max(s[4] for s in segs)
    norm = LogNorm(vmin=jmax / 1e4, vmax=jmax, clip=True)
    cmap = plt.get_cmap("Blues")
    fig, ax = plt.subplots(figsize=(7, 6.4), dpi=110)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    wires = sorted((s for s in segs if s[5] == "wire"), key=lambda s: s[4])
    if wires:
        ax.add_collection(
            LineCollection([[(s[0], s[1]), (s[2], s[3])] for s in wires], colors=cmap(norm([s[4] for s in wires]) * 0.85 + 0.15),
                           linewidths=1.6, capstyle="round")
        )
    vias = sorted((s for s in segs if s[5] == "via"), key=lambda s: s[4])
    if vias:
        ax.scatter([s[0] for s in vias], [s[1] for s in vias], c=[s[4] for s in vias], cmap=cmap, norm=norm, marker="s", s=22,
                   edgecolors="0.3", linewidths=0.4, zorder=3)
    for kind, tag, marker in (("wire", "W", "o"), ("via", "V", "D")):
        top = [u for u in result["units"] if u["kind"] == kind and u["rank"] <= TOP_N]
        ax.scatter([u["x"] for u in top], [u["y"] for u in top], s=150, facecolors="none", edgecolors="black", marker=marker,
                   linewidths=1.3, zorder=4)
        for u in top:
            ax.annotate(f"{tag}{u['rank']}", (u["x"], u["y"]), xytext=(6, 6), textcoords="offset points", fontsize=8,
                        bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "0.4", "lw": 0.5}, zorder=5)
    ax.set_xlim(die[0], die[2])
    ax.set_ylim(die[1], die[3])
    ax.set_aspect("equal")
    ax.set_xlabel("x (um)")
    ax.set_ylabel("y (um)")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.03, label="J (MA/cm²)", extend="min")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _units_table(result, kind):
    esc = html.escape
    tag = "W" if kind == "wire" else "V"
    rows = "".join(
        f"<tr><td>{tag}{u['rank']}</td><td>{esc(u['layer'])}</td><td>{u['x']:.2f} / {u['y']:.2f}</td>"
        f"<td>{u['j_ma_cm2']:.4g}</td><td>{_fmt_ratio(u['ratio_n1'])}</td><td>{_fmt_ratio(u['ratio_n2'])}</td>"
        f"<td>{u['share'] * 100:.3f}</td></tr>"
        for u in result["units"]
        if u["kind"] == kind and u["rank"] <= TOP_N
    )
    return (
        "<div class='t'><table><tr><th>#</th><th>Layer</th><th>x / y (um)</th><th>J (MA/cm²)</th>"
        "<th>Times longer than the first to fail, n=1</th><th>Times longer than the first to fail, n=2</th>"
        f"<th>Share of total {_words(result)['current']} (%)</th></tr>{rows}</table></div>"
    )


def _sensitivity_table(result, kind):
    esc = html.escape
    rows = []
    for s in result["scenarios"]:
        r = s["classes"][kind]
        rho = "n/a" if r["spearman"] is None else f"{r['spearman']:.3f}"
        label = "uniform temperature" if s["dt_c"] == 0 else f"{s['dt_c']}"
        ea = "any" if s["ea_ev"] is None else f"{s['ea_ev']:g}"
        n = "any" if s["n"] is None else f"{s['n']}"
        worst = esc(r["worst_id"]) + (" (different)" if r["changed"] else "")
        rows.append(
            f"<tr><td>{label}</td><td>{ea}</td><td>{n}</td><td>{rho}</td><td>{r['overlap'] * 100:.0f}</td>"
            f"<td>{worst}</td><td>{r['t_min_c']:.1f} to {r['t_max_c']:.1f}</td></tr>"
        )
    return (
        "<div class='t'><table><tr><th>ΔT (°C)</th><th>Ea (eV)</th><th>n</th><th>Rank agreement with the "
        "current-density order (1 = identical)</th><th>Worst-10% units in common (%)</th><th>Worst unit</th>"
        f"<th>Temperature seen (°C)</th></tr>{''.join(rows)}</table></div>"
    )


GLOSSARY = [
    ("J (current density)", "Current per cross-section area of metal, in MA/cm². Higher means more wear."),
    ("Rail / strap", "Rails are the long thin power or ground lines in the lowest metal layer; straps are the wide lines in higher layers."),
    ("Via", "A small vertical connection between two metal layers."),
    ("Pin connection", "A diagonal or short link inside a cell's power- or ground-pin metal, as listed in em.rpt. The links between the grid and the pin are absent from that file. Not ranked here."),
    ("Black's equation", "Failure time falls as current density rises (to the power n) and as temperature rises (by an Arrhenius factor with activation energy Ea)."),
    ("n and Ea", "Constants in Black's equation. n is the current-density exponent (1 or 2 here); Ea is the activation energy in eV (0.7 to 1.1 here)."),
    ("Times longer than the first to fail", "A unit's relative lifetime divided by the shortest relative lifetime in its class (wires or vias). 1.00x is the first to fail."),
    ("ΔT", "How much hotter the hottest spot of the temperature pattern is than the base temperature, in °C."),
    ("Rank agreement (Spearman)", "How closely two orderings match: 1 identical, -1 exactly reversed."),
    ("Worst-10% units in common", "Of the 10% most stressed units by current density, the share that is also in the 10% shortest-lived once temperature is added."),
]


def _usage_name(u):
    return f"{u['layer']} {KIND_NAME[u['kind']]} {u['id']}"


def limit_headline(result):
    """The largest usage with the reading it depends on, what is over, and what was left out."""
    lim = result["limits"]
    n_units = sum(p["n_units"] for p in lim["per_layer"])
    n_over = sum(p["n_over"] for p in lim["per_layer"])
    if not n_units:
        text = "No wire or via could be compared with a limit."
    else:
        worst = lim["top"][0]
        text = (f"Under PDNSim's supply model, reading via limits per cut, at the limit temperature of {lim['temperature_c']:g} °C, "
                f"the largest usage is {worst['usage'] * 100:.3g}% ({_usage_name(worst)}).")
        if worst["offset_match"]:
            text += " This via was matched by the offset rule: neither end of its em.rpt row is at the via."
        if n_over:
            text += f" {n_over} of {n_units} compared grid wires and vias exceed their limit under these assumptions."
        else:
            text += (" No grid wire or via listed in em.rpt exceeds its limit under these assumptions. This does not show the design "
                     "is safe: pin links, cell metal, real activity, AC/RMS limits and other temperatures are not checked.")
    if lim["undefined"]:
        text += f" {len(lim['undefined'])} wires or vias have no comparable limit and are listed below."
    unmatched = result["design"]["n_unmatched_rows"] + result["via_match"]["duplicate_rows"]
    if unmatched:
        text += f" {unmatched} rows of em.rpt matched no wire or via of their own and are not compared."
    failed = [c["id"] for c in result["checks"] if c["id"] in ("A1a", "A2") and c["passed"] is False]
    if failed:
        text += f" Check {' and '.join(failed)} did not pass (see Checks), so treat these figures with caution."
    return text


def _percent(usage):
    return f"{usage * 100:.0f}%" if usage >= 1 else f"{usage * 100:.3g}%"


def _temperature_condition(result):
    lim = result["limits"]
    library = lim["library_temperature_c"]
    power = ("the temperature of the cell library is not identified from this folder" if library is None
             else f"power comes from the cell library at {library:g} °C")
    text = (f"the temperature is higher: the limits hold at Tj = {lim['temperature_c']:g} °C and no derating is applied to the table; "
            f"{power}, and this report's own ranking assumes {result['assumptions']['t_base_c']:g} °C and above.")
    if not lim["derated"]:
        return text
    shown = "; ".join(
        f"at {d['t_c']:g} °C the largest usage would be {_percent(d['lowest'])} to {_percent(d['highest'])}, with something over "
        f"the limit in {d['n_over']} of {d['n_combinations']} combinations" for d in lim["derated"]
    )
    return (f"{text} ESTIMATE, not part of the technology file: scaling the limit by Black's equation (Ea {min(EA_LIST):g} to "
            f"{max(EA_LIST):g} eV, n {min(N_LIST)} to {max(N_LIST)}), {shown}.")


def _array_condition(result):
    array = result["limits"]["per_array"]
    over = "no via would be" if not array["n_over"] else f"{array['n_over']} {'via' if array['n_over'] == 1 else 'vias'} would be"
    return ("the via value is meant for a whole via array rather than each cut: it is read per cut here because the technology "
            f"file's comment says 'mA per via'; applied to each whole via instance instead, {over} over the limit and the worst would be at "
            f"{array['max_usage'] * 100:.3g}% ({array['worst_id']}).")


def _supply_condition(result):
    covered = [n["layer"] for n in result["limits"]["not_compared"] if n["supply_points"]]
    if not covered:
        return "the supply is not as PDNSim models it: another supply layout would change which wires and vias carry the current."
    layer = covered[0]
    return (f"the supply is not as PDNSim models it: {layer} carries no current because every node on it is a supply point, so {layer} "
            "is not compared, and neither is how current reaches it; each via current reflects only the load below that via.")


def _activity_condition(result):
    largest = result["limits"]["top"][0]["usage"]
    need = ("the worst unit is already over its limit" if largest > 1
            else f"current would need to rise {1 / largest:.3g} times for the worst unit to exceed its limit")
    return f"activity is higher: loads use {_activity_text(result)}, not simulated activity; {need}."


def limit_conditions(result):
    """What the headline figure depends on, each worked out from this run's data."""
    if not result["limits"]["top"]:
        return []
    array = [_array_condition(result)] if result["limits"]["per_array"] else []
    return [_temperature_condition(result), *array, _supply_condition(result), _activity_condition(result)]


def _limit_notes(result):
    lim = result["limits"]
    notes = [
        f"The limits are DC averages at {lim['temperature_c']:g} °C only, read from {lim['source']}.",
        "This is not signoff and gives no lifetime.",
        "Links from the grid to the cells and metal inside cells are not checked."
        + (" em.rpt does not list those links." if _no_pin_rows(result) else ""),
        f"Vias are compared {lim['via_basis']}; in a real array the edge cuts carry more.",
    ]
    notes += [f"{layer} has no limit in the technology file." for layer in lim["no_limit_layers"]]
    notes.append("AC/RMS limits and signal nets are not checked.")
    return notes


def _limits_html(result):
    esc = html.escape
    lim = result["limits"]
    layers = "".join(
        f"<tr><td>{esc(p['layer'])}</td><td>{p['kind']}</td><td>{p['limit']:g} {p['unit']}</td><td>{p['n_units']}</td>"
        f"<td>{p['max_usage'] * 100:.3g}</td><td>{p['n_over']}</td><td>{p['n_near']}</td><td>{esc(p['worst_id'])}</td></tr>"
        for p in lim["per_layer"]
    )
    layers += "".join(
        f"<tr><td>{esc(n['layer'])}</td><td>{n['kind']}</td><td colspan='6'>not compared: {esc(n['reason'])}</td></tr>"
        for n in lim["not_compared"]
    )
    top = "".join(
        f"<tr><td>{esc(u['id'])}</td><td>{u['kind']}</td><td>{esc(u['layer'])}</td><td>{u['usage'] * 100:.3g}</td>"
        f"<td>{u['current_a'] * 1000:.4g}</td><td>"
        + (f"{u['width_um']:.4g} um" if u["kind"] == "wire" else f"{u['n_cuts']} cuts")
        + f"</td><td>{u['j_ma_cm2']:.4g}</td><td>{'W' if u['kind'] == 'wire' else 'V'}{u['j_rank']}</td>"
        f"<td>{'yes' if u['offset_match'] else ''}</td></tr>"
        for u in lim["top"]
    )
    not_run = "".join(
        "<div class='card'><p><strong>The balance check was not run for this design</strong> (check A2).</p>"
        f"<p>{esc(c['detail'])}</p></div>"
        for c in result["checks"] if c["id"] == "A2" and c["passed"] is None
    )
    conditions = "".join(f"<li>{esc(t)}</li>" for t in limit_conditions(result))
    undefined = "".join(f"<li>{esc(u['id'])}: {esc(u['reason'])}</li>" for u in lim["undefined"])
    return "".join(
        [
            "<h2>Comparison with the technology file's current limits</h2>",
            not_run,
            f"<div class='card'><p>{esc(limit_headline(result))}</p>",
            f"<p>This changes if:</p><ul>{conditions}</ul>" if conditions else "",
            "</div>",
            "<ul>", "".join(f"<li>{esc(t)}</li>" for t in _limit_notes(result)), "</ul>",
            f"<p class='mut'>Usage is current over the limit. 'Near' counts {lim['near_fraction'] * 100:g}% to 100% of the limit; "
            "'over' counts above 100%. 'Offset rule' marks a via matched although neither end of its em.rpt row is at it.</p>",
            "<div class='t'><table><tr><th>Layer</th><th>Kind</th><th>Limit</th><th>Compared</th><th>Max usage (%)</th>"
            f"<th>Over</th><th>Near</th><th>Highest unit</th></tr>{layers}</table></div>",
            "<h3>Highest usage</h3>",
            "<div class='t'><table><tr><th>Unit</th><th>Kind</th><th>Layer</th><th>Usage (%)</th><th>Current (mA)</th>"
            f"<th>Width or cuts</th><th>J (MA/cm²)</th><th>Place by J</th><th>Offset rule</th></tr>{top}</table></div>",
            f"<h3>Without a comparable limit</h3><ul>{undefined}</ul>" if undefined else "",
        ]
    )


def _glossary(result):
    entries = dict(GLOSSARY)
    if _other_platform(result):
        entries["Rail / strap"] = ("Rails are the long thin power or ground lines along the cell rows; straps are the wide lines in "
                                   "higher layers.")
    if _no_pin_rows(result):
        del entries["Pin connection"]
    return entries.items()


def build_html(result):
    esc = html.escape
    d, a = result["design"], result["assumptions"]
    answers = "".join(f"<div class='card'><p>{esc(t)}</p></div>" for t in result["answers"])
    checks = "".join(
        f"<tr><td>{esc(c['id'])}</td><td>{esc(c['title'])}</td><td>{_status(c)}</td>"
        f"<td style='text-align:left'>{esc(c['detail'])}</td></tr>"
        for c in result["checks"]
    )
    layers = "".join(
        f"<tr><td>{esc(e['layer'])}</td><td>{e['kind']}</td><td>{e['count']}</td><td>{e['max_j']:.4g}</td><td>{e['sum_a']:.4g}</td></tr>"
        for e in result["layers"]
    )
    tables = "".join(
        f"<h3>Worst {TOP_N} {KIND_PLURAL[k]}</h3>{_units_table(result, k)}" for k in result["classes"]
    )
    sens = "".join(
        f"<h3>{KIND_PLURAL[k].capitalize()}</h3>{_sensitivity_table(result, k)}" for k in result["classes"]
    )
    limits = [
        supply_sentence(result),
        supply_dependence_sentence(result),
        f"Switching activity is not simulated: total current {d['total_current_a']:.4g} A comes from OpenROAD's power report "
        f"with the design's clock constraints (6_final.sdc) and {_activity_text(result)}.",
        f"Temperature and material constants are assumed: base {a['t_base_c']} °C, ΔT from 0 to {max(a['dt_c'])} °C, "
        f"Ea {min(a['ea_ev'])} to {max(a['ea_ev'])} eV, n {min(a['n'])} to {max(a['n'])}.",
        resolution_sentence(result),
        "Only the VSS (ground) net is analysed, not the power net." if _net_type(result) == "ground"
        else f"Only the {d['net']} net is analysed, not the ground net.",
        GRID_LINKS_NOTE if _no_pin_rows(result)
        else f"Pin connections ({result['pin_stats']['count']}) are excluded, so metal inside cells is not ranked.",
        "The ranking itself applies no current limits; the comparison with the technology file's limits is in its own section."
        if "limits" in result
        else "No allowed-current limits are applied: current density is compared between units, not against a limit.",
        "No lifetimes in years are given, only 'times longer than the first to fail'. Wires and vias are never compared on lifetime.",
        "The Blech effect (short wires resisting electromigration) is not modelled. This is not a signoff result.",
    ]
    limits += [note for note in (_stub_note(result), _via_resistance_note(result)) if note]
    stats = (
        f"<li>Rows in the current report: {d['n_rows']}; with current: {d['n_nonzero_rows']}; ranked pieces: {d['n_segments']}; "
        f"rows that matched nothing: {d['n_unmatched_rows']}.</li>"
        f"<li>Via rows with current: {result['via_match']['n_via_rows']}; matched share of via current "
        f"{result['via_match']['matched_current_share'] * 100:.3f}%; duplicate claims {result['via_match']['duplicate_rows']}.</li>"
        f"<li>Rows at or below {a['zero_current_a']:.2g} A are treated as no current.</li>"
        f"<li>{esc(power_source_sentence(result))}</li>"
        f"<li>Block pins of the net: "
        + (", ".join(f"{esc(p['name'])} ({p['n_shapes']} shapes, {p['n_top_shapes']} on {esc(str(a['top_layer']))})" for p in a["supply_pins"]["pins"]) or "none")
        + f"; {a['supply_pins']['n_top_wires_overlapped']} of {a['supply_pins']['n_top_wires']} {esc(str(a['top_layer']))} wire rectangles overlap a pin shape.</li>"
        + ("" if _no_pin_rows(result) else
           f"<li>Pin connections: {result['pin_stats']['count']}, summed {result['pin_stats']['sum_a']:.4g} A, largest "
           f"{result['pin_stats']['max_a']:.4g} A.</li>")
        + f"<li>Grid rows per layer (with current / all): "
        + ", ".join(f"{esc(k)} {g['nonzero']}/{g['total']}" for k, g in sorted(result["grid_rows"].items()))
        + "</li>"
        f"<li>Via current added without sign (A2u, information only), per adjacent layer pair, over {_words(result)['current']}: "
        + ", ".join(f"{esc(c['pair'])} {c['ratio']:.4f}" for c in result["conservation"])
        + "</li>"
    )
    return "".join(
        [
            "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
            "<meta name='viewport' content='width=device-width, initial-scale=1'>",
            f"<title>Power grid wear ranking: {esc(d['name'])}, {esc(d['net'])}</title><style>",
            ":root{color-scheme:light dark;--bg:#fcfcfb;--card:#fff;--fg:#0b0b0b;--mut:#52514e;--line:#e0dfda}",
            "@media(prefers-color-scheme:dark){:root{--bg:#1a1a19;--card:#242321;--fg:#fff;--mut:#c3c2b7;--line:#3a3933}}",
            "body{background:var(--bg);color:var(--fg);font:18px/1.6 system-ui,sans-serif;max-width:52rem;margin:0 auto;padding:1.5rem 1rem 3rem}",
            "h1{font-size:1.7rem;line-height:1.25}h2{font-size:1.25rem;margin-top:2.5rem}h3{font-size:1.05rem}",
            ".card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:.6rem 1.1rem;margin:.6rem 0}",
            ".card p{margin:.25rem 0}.mut{color:var(--mut)}img{max-width:100%;height:auto;border:1px solid var(--line);border-radius:6px;background:#fff}",
            ".t{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:.95rem}td,th{border-bottom:1px solid var(--line);padding:.5rem .6rem;text-align:right;vertical-align:top}",
            "th:first-child,td:first-child{text-align:left}dt{font-weight:600;margin-top:.6rem}dd{margin:0}",
            "details{margin-top:2.5rem}summary{cursor:pointer;font-weight:600}details li{font-size:.9rem;margin:.4rem 0}",
            "</style></head><body>",
            f"<h1>Which {_words(result)['kind']} wires and vias wear out first? {esc(d['name'])}, {esc(d['net'])}</h1>",
            f"<p class='mut'>A ranking of the {esc(d['net'])} {_words(result)['kind']} grid by current density (how hard each piece of metal is being pushed), "
            "turned into a relative wear order with Black's equation. "
            + ("The ranking compares pieces with each other; a separate section compares current with the technology file's limits.</p>"
               if "limits" in result else "It ranks pieces against each other, not against a limit.</p>"),
            "<h2>Short answers</h2>", answers,
            "<h2>Where the stress is</h2>",
            f"<img alt='Die map of current density' src='data:image/png;base64,{_die_map_png(result)}'>",
            f"<p class='mut'>Each line piece is a stretch of {_words(result)['kind']} rail or strap; each square is a via. Darker means more current per "
            f"area. Rings numbered W1–W{TOP_N} and V1–V{TOP_N} mark the most stressed wires and vias, matching the tables below. "
            "The colour scale starts at 1/10,000 of the maximum.</p>",
            "<h2>The most stressed units</h2>",
            "<p class='mut'>A wire here is a whole rail or strap, shown at its most stressed spot. 'Times longer than the first to fail' "
            "is at the same temperature everywhere.</p>",
            tables,
            "<h2>Per-layer summary</h2>",
            "<div class='t'><table><tr><th>Layer</th><th>Kind</th><th>Pieces</th><th>Max J (MA/cm²)</th><th>Summed current (A)</th></tr>",
            layers, "</table></div>",
            _limits_html(result) if "limits" in result else "",
            "<h2>What if the chip is warmer in some places?</h2>",
            "<p class='mut'>Each row is one made-up temperature pattern and set of constants. The hottest spot of the pattern is ΔT above "
            f"{a['t_base_c']} °C.</p>",
            sens,
            "<h2>Checks</h2>",
            "<div class='t'><table><tr><th>ID</th><th>Check</th><th>Result</th><th>Detail</th></tr>", checks, "</table></div>",
            "<h2>What this cannot tell you</h2><ul>", "".join(f"<li>{esc(t)}</li>" for t in limits), "</ul>",
            "<h2>Glossary</h2><dl>", "".join(f"<dt>{esc(k)}</dt><dd>{esc(v)}</dd>" for k, v in _glossary(result)), "</dl>",
            "<details><summary>Technical statistics</summary><ul>", stats, "</ul></details>",
            "</body></html>",
        ]
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, help="directory written by extract_em_segments.py")
    ap.add_argument("--labels", default=None, help="thermal label .npz (default data/<platform>_<design>_<tag>_thermal_labels.npz)")
    ap.add_argument("--t-base", type=float, default=105.0, help="base temperature in C")
    args = ap.parse_args()
    design = em_core.load_design(args.dir)
    meta = design["meta"]
    labels = args.labels or os.path.join(
        CONGESTION_DIR, "data", f"{meta['design'].replace('/', '_')}_{meta['tag']}_thermal_labels.npz"
    )
    pattern, flat = em_core.load_pattern(labels)
    result = rank(design, pattern, args.t_base, flat)
    with open(os.path.join(args.dir, "report.html"), "w") as f:
        f.write(build_html(result))
    with open(os.path.join(args.dir, "ranking.json"), "w") as f:
        json.dump({k: v for k, v in result.items() if not k.startswith("_")}, f, allow_nan=False)
    print(f"[em] {meta['design']}: {sum(u['kind'] == 'wire' for u in result['units'])} wires, "
          f"{sum(u['kind'] == 'via' for u in result['units'])} vias ranked")
    for c in result["checks"]:
        print(f"[em] {c['id']} {_status(c)}: {c['detail']}")
    print(f"[em] wrote {args.dir}/report.html and ranking.json")


if __name__ == "__main__":
    main()
