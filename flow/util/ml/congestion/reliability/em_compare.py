"""
Compare electromigration rankings of several runs of one design, and tabulate runs of different designs or nets.

The first directory is the reference; each other directory is compared with it unit by unit (same wire and via ids)
when it is the same design, tag, net and geometry, for example the same design at another switching-activity scale or
with a what-if supply layout (extract_em_segments.py --supply). A run with another supply gets an answer block on whether
the list of worst wires and vias survives the change. Two or more comparable --supply bumps runs also get a bump-pitch
scan table; when their --bump-interval values differ (or only some have one) the table is left out with a note. Runs that are not comparable are listed with the reason. The summary table covers every run.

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
TOP_N = 10
ID_LIST_CAP = 30
STAY_SHARE = 0.8
LEAVE_SHARE = 0.3
SUPPLY_TITLE = "Does the list of worst wires and vias survive a different supply layout?"
SUPPLY_NAME = {"design": "the design's own supply", "nopin": "a layout with the design's own pin removed", "quad": "a layout with supply points near the die quadrant centres"}
NOT_RANKED = "not ranked (no current above the zero threshold)"
KINDS = ("wire", "via")
SCAN_TITLE = "Bump-pitch scan"
NUMBER_WORD = {2: "two", 3: "three", 4: "four"}


def _supply_name(run: dict) -> str:
    if run["supply"] == "bumps":
        return (f"a layout with the design's own pin removed and bumps at {run['bump_pitch_um']:g} um pitch and "
                f"{run['bump_size_um']:g} um size"
                + (f" (bump interval {run['bump_interval']})" if "bump_interval" in run else ""))
    return SUPPLY_NAME[run["supply"]]


def _join(items: list) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def _bump_factor(meta: dict) -> dict:
    if meta.get("supply") != "bumps":
        return {}
    lines = (meta.get("bump_reported") or {}).get("lines") or []
    return {"bump_factor": ", ".join(dict.fromkeys(line["reduction"] for line in lines if line["reduction"])) or None}


def _bump_fields(source: dict) -> dict:
    if source.get("supply") != "bumps":
        return {}
    return {k: source[k] for k in ("bump_pitch_um", "bump_size_um", "bump_interval") if k in source}


def _read(directory, name):
    return em_core.read_json(os.path.join(directory, name))


def _check_status(check: dict) -> str:
    # an A2 without signed pairs comes from a ranking made before the signed check, whatever verdict it carries
    if check["id"] == "A2" and "pairs" not in check:
        return "not computed"
    return em_ranking._status(check)


def _a2_remedy(directory: str, checks: list, meta: dict) -> str:
    """What to do about a run whose A2 is not computed."""
    if meta.get("solve_failure"):
        return "extraction recorded why there is no circuit solve; see meta.json"
    if not all(os.path.exists(os.path.join(directory, n)) for n in (em_core.VIA_FLOW, em_core.SOLVE_META)):
        return "no circuit solve in the folder; re-run extraction"
    if any(c["id"] == "A2" and c.get("status") == "not computed" for c in checks):
        return "the circuit solve could not be used; see that run's report"
    return "the ranking is older than this check; re-run the ranking"


def load_run(directory: str) -> dict:
    ranking, meta, geometry = _read(directory, "ranking.json"), _read(directory, "meta.json"), _read(directory, "geometry.json")
    canonical = json.dumps({"wires": geometry["wires"], "vias": geometry["vias"]}, sort_keys=True, separators=(",", ":"))
    sources_path = os.path.join(directory, em_core.SOURCES)
    run = {
        "dir": directory, "design": meta["design"], "tag": meta["tag"], "net": meta["net"], "supply": meta.get("supply", "design"),
        "ir_summary": em_core.parse_ir_summary(os.path.join(directory, em_core.IR_REPORT)),
        "sources": em_core.parse_sources(sources_path, meta["dbu"]) if os.path.exists(sources_path) else None,
        "net_type": meta.get("net_type", "power"), "activity_scale": meta.get("activity_scale", 1.0),
        "total_current_a": ranking["design"]["total_current_a"], "power_source": ranking["design"]["power_source"],
        "geometry_key": hashlib.sha256(canonical.encode()).hexdigest(),
        "units": {u["id"]: {"kind": u["kind"], "j": u["j_ma_cm2"], "layer": u["layer"], "x": u["x"], "y": u["y"], "rank": u["rank"]}
                  for u in ranking["units"]},
        "checks": {c["id"]: _check_status(c) for c in ranking["checks"]},
        "a2_remedy": _a2_remedy(directory, ranking["checks"], meta),
        "top_layer": ranking["assumptions"]["top_layer"], "grid_rows": ranking["grid_rows"],
        "n_unmatched_rows": ranking["design"]["n_unmatched_rows"], "die_um": geometry.get("die"), **_bump_fields(meta),
        **_bump_factor(meta),
    }
    if run.get("bump_interval") == 1:
        rows = em_core.load_em_rows(os.path.join(directory, "em.rpt"))
        run["bump_sites"] = em_core.interval_site_check(meta, geometry, rows, run["sources"])
    return run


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


def rank_moves(ref: dict, other: dict, kind: str, n: int = TOP_N) -> list:
    """The reference's n worst units of one kind with their rank and J in the other run (None when it is not ranked there)."""
    top = sorted((i for i, u in ref["units"].items() if u["kind"] == kind), key=lambda i: ref["units"][i]["rank"])[:n]
    out = []
    for i in top:
        o = other["units"].get(i)
        out.append({"id": i, "ref_rank": ref["units"][i]["rank"], "other_rank": o["rank"] if o else None,
                    "j_ref": ref["units"][i]["j"], "j_other": o["j"] if o else None})
    return out


def _distinct_j(js: list) -> int:
    ordered = sorted(js, reverse=True)
    return sum(1 for k, j in enumerate(ordered) if k == 0 or ordered[k - 1] - j > ordered[0] * em_ranking.TIE_RELATIVE)


def cut_info(ref: dict, moves: list, kind: str, n: int = TOP_N) -> dict:
    """Ties at the reference's top-n cut and where its top n went: kept, ranks n+1 to 2n, beyond (or not ranked)."""
    js = sorted((u["j"] for u in ref["units"].values() if u["kind"] == kind), reverse=True)
    tol = js[0] * em_ranking.TIE_RELATIVE if js else 0.0
    cut_tied = len(js) > n and js[n - 1] - js[n] <= tol
    ranks = [m["other_rank"] for m in moves]
    ranked = sorted(r for r in ranks if r is not None)
    return {
        "cut_in_tie": cut_tied, "tie_size": sum(1 for j in js if abs(j - js[n - 1]) <= tol) if cut_tied else 0,
        "tie_j": js[n - 1] if cut_tied else None, "distinct_j_top": _distinct_j([m["j_ref"] for m in moves]),
        "median_rank": float(np.median(ranked)) if ranked else None,
        "n_near": sum(1 for r in ranks if r is not None and n < r <= 2 * n),
        "n_far": sum(1 for r in ranks if r is None or r > 2 * n),
    }


def _cut_clause(kind: str, info: dict, shown: int) -> str:
    parts = []
    if info["cut_in_tie"]:
        parts.append(f"The reference's top-{shown} cut falls inside a group of {info['tie_size']} {em_ranking.KIND_PLURAL[kind]} "
                     f"tied at {info['tie_j']:.4g} MA/cm², so which of them count as top {shown} is arbitrary.")
    if 2 * info["n_near"] > shown:
        parts.append(f"{info['n_near']} of the {shown} moved to ranks {shown + 1}-{2 * shown} (close to the top); "
                     f"{info['n_far']} moved beyond rank {2 * shown} or are not ranked.")
    if kind == "via":
        median = "n/a" if info["median_rank"] is None else f"{info['median_rank']:g}"
        parts.append(f"The {shown} worst vias have {info['distinct_j_top']} distinct J values (a stack of vias shares one J); "
                     f"their median rank in this run is {median}.")
    return " ".join(parts)


def _ids_text(ids: list) -> str:
    return ", ".join(ids[:ID_LIST_CAP]) + (f" and {len(ids) - ID_LIST_CAP} more" if len(ids) > ID_LIST_CAP else "")


def _only_text(p: dict) -> str:
    out = ""
    if p["only_ref"]:
        out += f" Ranked only in the reference: {_ids_text(p['only_ref'])}."
    if p["only_other"]:
        out += f" Ranked only in this run: {_ids_text(p['only_other'])}."
    return out


def kept_in_top(moves: list, n: int = TOP_N) -> int:
    return sum(m["other_rank"] is not None and m["other_rank"] <= n for m in moves)


def n_other_top_absent_in_ref(ref: dict, other: dict, kind: str, n: int = TOP_N) -> int:
    top = sorted((i for i, u in other["units"].items() if u["kind"] == kind), key=lambda i: other["units"][i]["rank"])[:n]
    return sum(i not in ref["units"] for i in top)


def summary_rows(runs: list) -> list:
    rows = []
    for r in runs:
        ir, sources = r.get("ir_summary"), r.get("sources")
        row = {"dir": r["dir"], "design": r["design"], "net": r["net"], "scale": r["activity_scale"],
               "supply": r.get("supply", "design"), "drop_pct": ir["drop_pct"] if ir else None,
               "worst_drop_v": ir["worst_drop_v"] if ir else None, "sources_total": sources["total"] if sources else None,
               "total_current_a": r["total_current_a"], "A1a": r["checks"].get("A1a"),
               "A2": r["checks"].get("A2", "not computed"), "A2u": r["checks"].get("A2u", "not computed"), **_bump_fields(r)}
        for kind in KINDS:
            unit, j, tied = _worst(r, kind)
            row.update({f"worst_{kind}_id": unit, f"worst_{kind}_j": j, f"worst_{kind}_tied": tied})
        rows.append(row)
    return rows


def _bump_runs(ref: dict, runs: list) -> list:
    """Comparable --supply bumps runs, finest pitch first."""
    return sorted((r for r in runs if r.get("supply") == "bumps" and comparable(ref, r)[0]),
                  key=lambda r: (r["bump_pitch_um"], r["bump_size_um"]))


def _kept(base: dict, other: dict, kind: str):
    moves = rank_moves(base, other, kind)
    return kept_in_top(moves, len(moves)) if moves else None


def _supply_geometry(run: dict) -> dict:
    """Bumps kept and how far the die is from its supply nodes; None where the run does not record what is needed."""
    sources, size, die = run.get("sources"), run.get("bump_size_um"), run.get("die_um")
    centres = em_core.bump_centres(sources["points_um"], size) if sources and size else None
    distance = em_core.supply_distance(die, sources["points_um"]) if sources and die else None
    return {"bumps_kept": None if centres is None else len(centres), "bump_centres_um": centres,
            "dist_mean_um": distance["mean_um"] if distance else None, "dist_max_um": distance["max_um"] if distance else None}


def scan_reference(ref: dict):
    """The as-designed reference's row for the distance columns; None when the reference is another supply."""
    if ref.get("supply") != "design":
        return None
    ir = ref.get("ir_summary")
    return dict(_supply_geometry(ref), drop_pct=ir["drop_pct"] if ir else None)


def scan_skip_note(ref: dict, runs: list):
    """Why the bump runs get no scan table although there are enough of them; None otherwise."""
    bumps = _bump_runs(ref, runs)
    intervals = list(dict.fromkeys(r.get("bump_interval") for r in bumps))
    if len(bumps) < 2 or len(intervals) < 2:
        return None
    shown = ", ".join("none given" if i is None else str(i) for i in intervals)
    return f"No bump-pitch scan table: the bump runs have different bump intervals ({shown}), which one table must not mix."


def scan_rows(ref: dict, runs: list) -> list:
    bumps = _bump_runs(ref, runs)
    if len(bumps) < 2 or scan_skip_note(ref, runs):
        return []
    finest, rows = bumps[0], []
    for r in bumps:
        ir, sources = r.get("ir_summary"), r.get("sources")
        row = {"pitch_um": r["bump_pitch_um"], "size_um": r["bump_size_um"], "sources_total": sources["total"] if sources else None,
               "sources_by_layer": sources["by_layer"] if sources else None, "drop_pct": ir["drop_pct"] if ir else None,
               "A1a": r["checks"].get("A1a"), "A2": r["checks"].get("A2", "not computed"), "reduction": r.get("bump_factor"),
               **_supply_geometry(r)}
        if "bump_interval" in r:
            row.update(interval=r["bump_interval"], site_check=r.get("bump_sites"))
        for kind in KINDS:
            unit, j, _ = _worst(r, kind)
            row.update({f"worst_{kind}_id": unit, f"worst_{kind}_j": j, f"kept_vs_ref_{kind}": _kept(ref, r, kind),
                        f"kept_vs_finest_{kind}": "—" if r is finest else _kept(finest, r, kind),
                        f"spearman_vs_ref_{kind}": compare_pair(ref, r, kind)["spearman"]})
        rows.append(row)
    return rows


def _distance_orders_drop(table: list) -> bool:
    """Whether sorting the rows by mean distance to a supply node also sorts them by worst IR drop, with no ties."""
    if any(r["dist_mean_um"] is None or r["drop_pct"] is None for r in table):
        return False
    ordered = sorted(table, key=lambda r: r["dist_mean_um"])
    return all(a["dist_mean_um"] < b["dist_mean_um"] and a["drop_pct"] < b["drop_pct"] for a, b in zip(ordered, ordered[1:]))


def _scan_site_claim(rows: list) -> str:
    interval = rows[0]["interval"]
    if interval != 1:
        return f"With bump interval {interval} which bump sites were kept is not checked."
    checks = [r["site_check"] for r in rows]
    unconfirmed = [f"{r['pitch_um']:g}/{r['size_um']:g}" for r, c in zip(rows, checks) if c is None or not c["confirmed"]]
    if unconfirmed:
        noun = "row" if len(unconfirmed) == 1 else "rows"
        return (f"With bump interval 1 the site rule inferred from the exported circuit is not confirmed for the {_join(unconfirmed)} um "
                f"{noun}, so it is not confirmed that every bump site was kept there.")
    return ("With bump interval 1 PDNSim tied supply nodes to every bump site with its centre on the die in every row (sites: "
            f"{_join([str(c['sites']) for c in checks])}), by a rule inferred from the exported circuit, not from PDNSim's source, that "
            "reproduces each row's supply-node set exactly.")


def _scan_site_sentence(rows: list) -> str:
    """First scan sentence for runs made with a --bump-interval."""
    text = (f"Supply nodes are top-layer nodes PDNSim tied to the supply for its bumps, not bumps. {_scan_site_claim(rows)} "
            "Changing the pitch still changes how many bump sites are on the die and where the pattern sits relative to the die edge, "
            "so differences between rows are not an effect of pitch alone.")
    if _distance_orders_drop(rows):
        text += " Mean distance to a supply node orders the rows the same way as worst IR drop."
    return text


def _scan_layout_sentence(rows: list, reference) -> str:
    factors = ", ".join(dict.fromkeys(r["reduction"] for r in rows if r["reduction"]))
    factor = f" (its 'reduction factor of {factors}')" if factors else ""
    counts = [r["bumps_kept"] for r in rows]
    here = "" if None in counts else f" (here {_join([str(c) for c in counts])} bumps)"
    chiefly = (", chiefly how far the die is from its nearest bump,"
               if _distance_orders_drop(rows + ([reference] if reference else [])) else "")
    return ("Supply nodes are top-layer nodes under the bumps PDNSim kept, not bumps. PDNSim keeps only some bump sites"
            f"{factor} at fixed positions, so changing the pitch also changes how many bumps there are and where they sit{here}. "
            f"Differences between rows reflect those particular layouts{chiefly} and cannot be read as an effect of pitch.")


def _scan_tie_sentence(ref: dict, bumps: list):
    """Caveat on the kept counts from tied via stacks and tied top-10 cuts; None when neither occurs."""
    bases = [("the reference", ref), ("the finest-pitch run", bumps[0])]
    bases += [(f"the {r['bump_pitch_um']:g}/{r['bump_size_um']:g} um run", r) for r in bumps[1:]]
    bases = bases[:1] + [(label, base) for label, base in bases[1:] if base is not ref]
    distinct, cuts, shown = [], {}, 0
    for kind in KINDS:
        for label, base in bases:
            moves = rank_moves(base, base, kind)
            if not moves:
                continue
            info = cut_info(base, moves, kind)
            if info["cut_in_tie"]:
                cuts.setdefault(kind, []).append(f"in {label}")
            if kind == "via" and (base is ref or base is bumps[0]):
                shown = len(moves)
                distinct.append((info["distinct_j_top"], len(moves), label))
    parts = []
    if any(d < n for d, n, _ in distinct):
        counts = " and ".join(f"{d} in {label}" for d, _, label in distinct)
        parts.append(f"vias come in tied stacks (distinct J values among the {shown} worst vias: {counts})")
    if cuts:
        where = ", and for ".join(f"{em_ranking.KIND_PLURAL[kind]} {_join(places)}" for kind, places in cuts.items())
        parts.append(f"the top-{TOP_N} cut falls inside a tie for {where}")
    if not parts:
        return None
    text = " and ".join(parts)
    return f"{text[0].upper()}{text[1:]}, so read the kept counts with that in mind."


def scan_sentences(ref: dict, runs: list, rows: list) -> list:
    count = NUMBER_WORD.get(len(rows), str(len(rows)))
    out = [_scan_site_sentence(rows) if "interval" in rows[0] else _scan_layout_sentence(rows, scan_reference(ref)),
           f"{count.capitalize()} pitches, one bump position pattern each, with bump count and position changing along with pitch; "
           "this is not a convergence study."]
    tie = _scan_tie_sentence(ref, _bump_runs(ref, runs))
    return out + ([tie] if tie else [])


def _scale_ratio(ref, other):
    return other["activity_scale"] / ref["activity_scale"]


def _verdict(p: dict) -> str:
    margins = [m for m in (p["margin_ref_pct"], p["margin_other_pct"]) if m is not None]
    if p["worst_same"]:
        return "unchanged"
    if margins and min(margins) < NEAR_TIE_PCT:
        return f"changed between two near-tied groups (margin {min(margins):.2f}%)"
    return "changed"


def _stay_word(kept: int, shown: int) -> str:
    if kept >= STAY_SHARE * shown:
        return "most stay"
    if kept <= LEAVE_SHARE * shown:
        return "most leave"
    return "about half stay"


def supply_answer(ref: dict, other: dict, pair_results: dict) -> dict:
    """Answer block on whether the worst wires and vias survive a change of supply layout."""
    label = os.path.basename(os.path.normpath(other["dir"]))
    sentences, classes = [], {}
    current = "ground return current" if ref["net_type"] == "ground" else "supply current"
    ratio = other["total_current_a"] / ref["total_current_a"]
    if _scale_ratio(ref, other) == 1:
        note = "(the loads are the same, so this should be 1.000)"
    else:
        note = ("(the switching activity differs between these runs as well as the supply, so the changes below mix the two "
                "effects)")
    sentences.append(f"{label} uses {_supply_name(other)}, against {_supply_name(ref)} in the reference. "
                     f"Total {current} is {ratio:.3f}x the reference {note}.")
    ir_ref, ir_other = ref.get("ir_summary"), other.get("ir_summary")
    if ir_ref and ir_other:
        sentences.append(f"Worst IR drop: {ir_ref['drop_pct']:.2f}% in the reference and {ir_other['drop_pct']:.2f}% in this run "
                         f"({ir_ref['worst_drop_v']:.3g} V and {ir_other['worst_drop_v']:.3g} V, from PDNSim's report).")
    src_ref, src_other = ref.get("sources"), other.get("sources")
    sentences.append("Supply points: "
                     + (f"{src_ref['total']}" if src_ref else "not recorded") + " in the reference and "
                     + (f"{src_other['total']}" if src_other else "not recorded") + " in this run (counted from PDNSim's exported circuit).")
    for run in (ref, other):
        status, name = run["checks"].get("A2", "not computed"), os.path.basename(os.path.normpath(run["dir"]))
        a2 = f"A2, the signed check that via currents add up to the {current},"
        if status == "FAIL":
            sentences.append(f"{a2} fails for run {name}.")
        elif status == "not computed":
            remedy = run.get("a2_remedy", "re-run the ranking; if there is no circuit solve, re-extract")
            sentences.append(f"{a2} was not computed for run {name} ({remedy}).")
    for kind, p in pair_results.items():
        plural = em_ranking.KIND_PLURAL[kind]
        moves = rank_moves(ref, other, kind)
        kept = kept_in_top(moves, len(moves))
        moved = [m["other_rank"] for m in moves if m["other_rank"] is None or m["other_rank"] > len(moves)]
        moved_text = ", ".join(str(r) if r is not None else "not ranked" for r in moved)
        rho = "n/a" if p["spearman"] is None else f"{p['spearman']:.3f}"
        overlap = "n/a" if p["overlap_worst10"] is None else f"{p['overlap_worst10'] * 100:.0f}%"
        absent = n_other_top_absent_in_ref(ref, other, kind, len(moves))
        text = (f"{kind.capitalize()}: order agreement {rho} over the {p['n_common']} {plural} ranked in both runs; worst 10% in common "
                f"{overlap}; worst {kind} {_verdict(p)}. {kept} of the {len(moves)} worst {plural} stay in the top {len(moves)} "
                f"({_stay_word(kept, len(moves))})" + (f"; the rest move to ranks {moved_text}." if moved else "."))
        text += (f" {len(p['only_ref'])} {plural} are ranked only in the reference and {len(p['only_other'])} only in this run, and are "
                 f"left out of the agreement; {absent} of this run's top {len(moves)} are not ranked in the reference."
                 + _only_text(p))
        if p["worst_other"] and p["worst_other"][0] not in ref["units"]:
            where = "as designed" if ref["supply"] == "design" else _supply_name(ref)
            text += f" The worst {kind} here ({p['worst_other'][0]}) carries no current in the reference run ({where})."
        info = cut_info(ref, moves, kind)
        clause = _cut_clause(kind, info, len(moves))
        sentences.append(f"{text} {clause}" if clause else text)
        classes[kind] = {"moves": moves, "kept": kept, "shown": len(moves), "reading": _stay_word(kept, len(moves)),
                         "n_other_top_absent_in_ref": absent, **info}
    sentences.append("Reading aid, not a pass mark: 8 or more of 10 staying reads as most stay, 3 or fewer as most leave, and "
                     "anything between as about half stay; the words ignore ties and how far a unit moved, which the clauses "
                     "beside them state. This is a what-if, not a real pad or bump layout; it says nothing about which layout is right.")
    return {"title": SUPPLY_TITLE, "sentences": sentences, "classes": classes}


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
        verdict = _verdict(p)
        text = (
            f"{kind.capitalize()} order agreement {rho}; worst 10% of {em_ranking.KIND_PLURAL[kind]} in common {overlap}; "
            f"worst {kind} {verdict}."
        )
        if p["only_ref"] or p["only_other"]:
            text += (f" {len(p['only_ref'])} {em_ranking.KIND_PLURAL[kind]} only in the reference and {len(p['only_other'])} only in this run are left out of the agreement."
                     + _only_text(p))
        out.append(text)
    return out


def _high_drop_warnings(runs: list) -> list:
    found = [(r["dir"], em_ranking.high_drop_warning(r["ir_summary"]["drop_pct"])) for r in runs if r.get("ir_summary")]
    return [f"{os.path.basename(os.path.normpath(d))}: {warning}" for d, warning in found if warning]


def build_compare(dirs: list) -> dict:
    runs = [load_run(d) for d in dirs]
    ref, pairs, skipped = runs[0], [], []
    for other in runs[1:]:
        ok, reason = comparable(ref, other)
        if not ok:
            skipped.append({"dir": other["dir"], "reason": reason})
            continue
        results = {k: compare_pair(ref, other, k) for k in KINDS if any(u["kind"] == k for u in ref["units"].values())}
        entry = {"ref": ref["dir"], "other": other["dir"], "scale_ratio": _scale_ratio(ref, other), "classes": results,
                 "sentences": pair_sentences(ref, other, results)}
        if ref["supply"] != other["supply"]:
            entry["supply_answer"] = supply_answer(ref, other, results)
        pairs.append(entry)
    report = {"reference": ref["dir"], "summary": summary_rows(runs), "pairs": pairs, "not_comparable": skipped,
              "runs": [{k: v for k, v in r.items() if k not in ("units", "grid_rows")} for r in runs]}
    rows = scan_rows(ref, runs)
    if rows:
        report.update(scan=rows, scan_reference=scan_reference(ref), scan_sentences=scan_sentences(ref, runs, rows))
    note = scan_skip_note(ref, runs)
    if note:
        report["scan_note"] = note
    warnings = _high_drop_warnings(runs)
    if warnings:
        report["warnings"] = warnings
    return report


def _num(v, fmt):
    return "n/a" if v is None else format(v, fmt)


def _supply_cell(row: dict) -> str:
    if row["supply"] == "bumps":
        interval = f" interval {row['bump_interval']}" if "bump_interval" in row else ""
        return f"bumps {row['bump_pitch_um']:g}/{row['bump_size_um']:g}{interval}"
    return row["supply"]


def _moves_table(kind, moves, other_label):
    rows = "".join(
        f"<tr><td>{html.escape(m['id'])}</td><td>{m['ref_rank']}</td>"
        f"<td>{m['other_rank'] if m['other_rank'] is not None else NOT_RANKED}</td>"
        f"<td>{m['j_ref']:.4g}</td><td>{_num(m['j_other'], '.4g')}</td></tr>"
        for m in moves
    )
    return (f"<h3>Worst {len(moves)} {em_ranking.KIND_PLURAL[kind]} of the reference in {html.escape(other_label)}</h3>"
            "<div class='t'><table><tr><th>Unit</th><th>Rank in the reference</th><th>Rank in this run</th>"
            f"<th>J in the reference (MA/cm²)</th><th>J in this run (MA/cm²)</th></tr>{rows}</table></div>")


def _scan_reference_html(reference, columns: tuple) -> str:
    if reference is None:
        return ""
    filled = {"Pitch (um)": "as designed (reference)", "Worst IR drop (%)": _num(reference["drop_pct"], ".2f"),
              "Mean distance to a supply node (um)": _num(reference["dist_mean_um"], ".0f"),
              "Max distance to a supply node (um)": _num(reference["dist_max_um"], ".0f")}
    return "<tr>" + "".join(f"<td>{filled.get(h, '—')}</td>" for h in columns) + "</tr>"


def _centres_text(centres) -> str:
    return "n/a" if centres is None else "; ".join(f"({x:.0f}, {y:.0f})" for x, y in centres)


def _scan_html(report: dict) -> str:
    if "scan_note" in report:
        return f"<h2>{SCAN_TITLE}</h2><p>{html.escape(report['scan_note'])}</p>"
    if "scan" not in report:
        return ""
    esc = html.escape
    rows = "".join(
        f"<tr><td>{r['pitch_um']:g}</td><td>{r['size_um']:g}</td>" + (f"<td>{r['interval']}</td>" if "interval" in r else "")
        + f"<td>{_num(r['sources_total'], 'd')}</td>"
        f"<td>{esc(', '.join(f'{k} ({n})' for k, n in sorted((r['sources_by_layer'] or {}).items())) or 'n/a')}</td>"
        f"<td>{_num(r['bumps_kept'], 'd')}</td><td>{_centres_text(r['bump_centres_um'])}</td>"
        f"<td>{_num(r['dist_mean_um'], '.0f')}</td><td>{_num(r['dist_max_um'], '.0f')}</td>"
        f"<td>{_num(r['drop_pct'], '.2f')}</td>"
        + "".join(f"<td>{esc(str(r[f'worst_{k}_id']))} ({_num(r[f'worst_{k}_j'], '.4g')})</td>" for k in KINDS)
        + "".join(f"<td>{'n/a' if r[f'{key}_{k}'] is None else r[f'{key}_{k}']}</td>"
                  for key in ("kept_vs_ref", "kept_vs_finest") for k in KINDS)
        + "".join(f"<td>{_num(r[f'spearman_vs_ref_{k}'], '.3f')}</td>" for k in KINDS)
        + f"<td>{esc(str(r['A1a']))}</td><td>{esc(str(r['A2']))}</td></tr>"
        for r in report["scan"]
    )
    columns = (
        "Pitch (um)", "Size (um)", "Supply nodes tied for bumps", "By layer", "Bumps kept", "Bump centres (um)",
        "Mean distance to a supply node (um)", "Max distance to a supply node (um)", "Worst IR drop (%)", "Worst wire (J, MA/cm²)",
        "Worst via (J, MA/cm²)", f"Wires kept in the reference's top {TOP_N}", f"Vias kept in the reference's top {TOP_N}",
        f"Wires kept in the finest pitch's top {TOP_N}", f"Vias kept in the finest pitch's top {TOP_N}",
        "Wire rank agreement with the reference", "Via rank agreement with the reference", "A1a", "A2")
    if "interval" in report["scan"][0]:
        columns = columns[:2] + ("Bump interval",) + columns[2:]
    head = "".join(f"<th>{h}</th>" for h in columns)
    return (f"<h2>{SCAN_TITLE}</h2>" + "".join(f"<p>{esc(t)}</p>" for t in report["scan_sentences"])
            + f"<div class='t'><table><tr>{head}</tr>{_scan_reference_html(report['scan_reference'], columns)}{rows}</table></div>")


def build_html(report: dict) -> str:
    esc = html.escape
    answers = report.get("warnings", []) + [s for p in report["pairs"] for s in p["sentences"]]
    answers +=[f"{os.path.basename(os.path.normpath(s['dir']))} was not compared with the reference: {s['reason']}." for s in report["not_comparable"]]
    if any(p["scale_ratio"] != 1 for p in report["pairs"]):
        answers.append("The activity change is applied to the input-port switching activity of OpenROAD's power report (clock activity and leakage are unchanged); it does not stand for real workload activity (no VCD or SAIF).")
    cards = "".join(f"<div class='card'><p>{esc(t)}</p></div>" for t in answers)
    supply = "".join(
        f"<h2>{esc(p['supply_answer']['title'])} ({esc(os.path.basename(os.path.normpath(p['other'])))})</h2>"
        + "".join(f"<div class='card'><p>{esc(t)}</p></div>" for t in p["supply_answer"]["sentences"])
        + "".join(_moves_table(k, c["moves"], os.path.basename(os.path.normpath(p["other"]))) for k, c in p["supply_answer"]["classes"].items())
        for p in report["pairs"] if "supply_answer" in p
    )
    rows = "".join(
        f"<tr><td>{esc(os.path.basename(os.path.normpath(r['dir'])))}</td><td>{esc(r['design'])}</td><td>{esc(r['net'])}</td>"
        f"<td>{esc(_supply_cell(r))}</td><td>{r['scale']:g}</td><td>{r['total_current_a']:.4g}</td>"
        f"<td>{_num(r['drop_pct'], '.2f')}</td><td>{_num(r['sources_total'], 'd')}</td>"
        f"<td>{esc(str(r['worst_wire_id']))} ({_num(r['worst_wire_j'], '.4g')})</td>"
        f"<td>{esc(str(r['worst_via_id']))} ({_num(r['worst_via_j'], '.4g')})</td><td>{esc(str(r['A1a']))}</td><td>{esc(str(r['A2']))}</td><td>{esc(str(r['A2u']))}</td></tr>"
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
        "<h2>Short answers</h2>", cards, _scan_html(report), supply,
        "<h2>Against the reference</h2><div class='t'><table><tr><th>Run</th><th>Class</th><th>Units in common</th>"
        "<th>Current ratio</th><th>Rank agreement</th><th>Worst-10% in common</th><th>Same worst unit</th></tr>",
        pair_rows, "</table></div>",
        "<h2>All runs</h2><div class='t'><table><tr><th>Run</th><th>Design</th><th>Net</th><th>Supply</th><th>Activity scale</th>"
        "<th>Total current (A)</th><th>Worst IR drop (%)</th><th>Supply points</th><th>Worst wire (J, MA/cm²)</th><th>Worst via (J, MA/cm²)</th><th>A1a</th><th>A2 (signed via current check)</th>"
        "<th>A2u (via currents added without sign)</th></tr>",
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
    for s in report.get("warnings", []):
        print(f"[em] {s}")
    for p in report["pairs"]:
        for s in p["sentences"]:
            print(f"[em] {s}")
        for s in p.get("supply_answer", {}).get("sentences", []):
            print(f"[em] {s}")
    for s in report.get("scan_sentences", []):
        print(f"[em] {s}")
    if "scan_note" in report:
        print(f"[em] {report['scan_note']}")
    for s in report["not_comparable"]:
        print(f"[em] {s['dir']}: not compared: {s['reason']}")
    print(f"[em] wrote {args.out}/compare.json and compare.html")


if __name__ == "__main__":
    main()
