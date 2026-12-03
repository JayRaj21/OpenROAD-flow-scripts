"""
One local HTML page that puts the existing electromigration (EM) rankings of three designs side by side, with
their checks, worst wires and vias, temperature scenarios and supply what-ifs.

This is a pure renderer: every number comes from the ranking.json of each design's run folder and the compare.json
of its supply comparison (plus, for the bump pattern only, the ranking.json of a pin-removed run it names); it only
counts, compares and formats listed values. A missing file or field shows "not available". The --base runs must be
as-designed VDD runs, and each comparison must have its --base folder as the reference.

From flow/:
  python3 util/ml/congestion/reliability/em_overview.py --out util/ml/congestion/experiments/em/overview.html
"""

import argparse
import html
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import em_compare  # noqa: E402
import em_core  # noqa: E402
import em_ranking  # noqa: E402

EM_DIR = os.path.join(em_core.CONGESTION_DIR, "experiments", "em")
DESIGNS = ("gcd", "ibex", "swerv")
BASE_DIRS = [os.path.join(EM_DIR, f"nangate45_{d}_base") for d in DESIGNS]
SUPPLY_DIRS = [os.path.join(EM_DIR, f"compare_{d}_supply") for d in DESIGNS]
NA = "not available"
NOT_MATCHING = "not a matching supply comparison"
KINDS = em_compare.KINDS
PLURAL = em_ranking.KIND_PLURAL
TOP_N = em_ranking.TOP_N
NEAR_PCT = em_compare.NEAR_TIE_PCT
PLANNED_CHECK = "A1d"
CHECK_NAMES = {
    "A1a": "Via currents in the tool's report matched to real vias",
    "A1b": f"Pin links listed in the tool's report: none carries more than the busiest ranked {em_core.PIN_LAYER} wire",
    "A1c": "Short links inside cell pins, left out of the ranking",
    PLANNED_CHECK: "Share of report rows matched, as first planned",
    "A2": "Via currents between each pair of layers add up to the supply current",
    "A2u": "The same via sum ignoring current direction",
    "A5": "Note on current balance",
}
LEGEND = ("pass: the check's condition holds. fail: it does not. reported: a number written down with no pass mark of its own. "
          "info: background, no pass mark. not computed: the data needed was not there.")
LAYOUT_NAME = {"design": "as designed", "nopin": "own power pin removed", "quad": "points near the quarter centres"}
# PDNSim's default bump pitch and size (um), the pattern the logged descriptions below belong to.
DEFAULT_BUMP = (140, 70)
# Not derivable from the files this page reads: the compare data holds no bump positions for the pin-removed runs.
LOGGED_NOPIN = {
    "nangate45/ibex": "is a single bump in one corner of the die",
    "nangate45/swerv": "is three bumps",
}

GLOSSARY = [
    ("Electromigration (EM)", "Slow damage to metal caused by the current flowing through it."),
    ("Current density (J)", "Current divided by the cross-section of the metal, in MA/cm². Higher means the metal is pushed harder."),
    ("Wire / via", "A wire is a power rail or strap in one metal layer; a via is a small vertical link between two layers."),
    ("Supply point", "A spot on the power grid where the analysis lets current in."),
    ("Power pin / bump", "A power pin is metal the design itself declares as its power entry; a bump is a pad-like entry point that the analysis assumes."),
    ("IR drop", "How far the voltage falls between the supply and the cells, as a percentage of the supply voltage."),
    ("PDNSim", "The OpenROAD power-grid analysis tool that produced the currents."),
    ("Black's equation", "A formula in which wear speeds up with higher current density and higher temperature."),
    ("Tie", "Two or more units with exactly the same current density, so their order among themselves means nothing."),
    ("Order agreement (Spearman)", "How alike two orderings are: 1 is the same order, 0 is no relation, -1 is exactly reversed."),
]


def esc(value) -> str:
    return html.escape(str(value))


def _get(obj, *keys):
    for key in keys:
        if not isinstance(obj, dict) or key not in obj:
            return None
        obj = obj[key]
    return obj


def _number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _fmt(value, spec: str, unit: str = "", scale: float = 1) -> str:
    if _number(value) is None:
        return NA
    return f"{value * scale:{spec}}{unit}"


def _load(directory: str, name: str):
    path = os.path.join(directory, name)
    return em_core.read_json(path) if os.path.exists(path) else None


def _stored_path(path: str) -> str:
    """A folder named inside a compare.json; relative ones are relative to flow/, where em_compare.py is run from."""
    return os.path.realpath(os.path.join(em_core.FLOW_DIR, path))


def _require_as_designed(ranking, directory: str) -> None:
    found = tuple(_get(ranking, "design", key) for key in ("supply", "activity_scale", "net"))
    if found != ("design", 1, "VDD"):
        raise SystemExit(f"--base {directory} is not an as-designed VDD run: it records supply {found[0]!r}, activity scale "
                         f"{found[1]!r} and net {found[2]!r} (needed 'design', 1 and 'VDD'); nothing was written.")


def _nopin_bump(compare):
    """The bump pattern recorded by the comparison's pin-removed run, or None."""
    for run in _get(compare, "runs") or []:
        if run.get("supply") == "nopin" and "dir" in run:
            return _get(_load(_stored_path(run["dir"]), "ranking.json"), "assumptions", "bump")
    return None


def load_designs(base_dirs: list, supply_dirs: list) -> list:
    out = []
    for base, supply in zip(base_dirs, supply_dirs):
        ranking, compare = _load(base, "ranking.json"), _load(supply, "compare.json")
        if ranking is not None:
            _require_as_designed(ranking, base)
        label = _get(ranking, "design", "name") or os.path.basename(os.path.normpath(base))
        out.append({"label": label, "base_dir": base, "ranking": ranking, "compare": compare,
                    "nopin_bump": _nopin_bump(compare)})
    return out


def _units(ranking, kind: str):
    """Units of one kind in rank order; None when the list or any rank is missing."""
    units = _get(ranking, "units")
    if units is None:
        return None
    chosen = [u for u in units if u.get("kind") == kind]
    if not chosen or any(u.get("rank") is None for u in chosen):
        return None
    return sorted(chosen, key=lambda u: u["rank"])


def _same_j(a, b) -> bool:
    return a is not None and b is not None and abs(a - b) <= max(a, b) * em_ranking.TIE_RELATIVE


def _points_text(ranking) -> str:
    total = _number(_get(ranking, "assumptions", "sources", "total"))
    layers = _get(ranking, "assumptions", "sources", "by_layer")
    if total is None or not layers:
        return f"supply points {NA}"
    return f"{total} supply points on {', '.join(sorted(layers))}"


def _uses_tool_default(ranking) -> bool:
    """Whether the design has no power pin, so its own run already uses the tool's default bump."""
    return bool(_get(ranking, "assumptions", "bump")) and _get(ranking, "assumptions", "supply_pins", "pins") == []


def _all_top_points_supplied(ranking) -> bool:
    return any(a.startswith("PDNSim tied every ") for a in _get(ranking, "answers") or [])


def _default_bump_text(ranking) -> str:
    bump = _get(ranking, "assumptions", "bump")
    die, size = _get(ranking, "design", "die_um"), _number(bump.get("size_um"))
    text = (f"no power pin, so the tool's default bump ({_fmt(bump.get('x_pitch_um'), 'g', ' um')} pitch, "
            f"{_fmt(size, 'g', ' um')} size)")
    larger = die is not None and size is not None and size >= max(die[2] - die[0], die[3] - die[1])
    if larger and _all_top_points_supplied(ranking):
        text += ", which is larger than the whole die, makes every top-layer point a supply point"
    else:
        text += " is assumed"
    return f"{text}; {_points_text(ranking)}"


def power_entry(ranking) -> str:
    assumptions = _get(ranking, "assumptions")
    if assumptions is None or "bump" not in assumptions:
        return NA
    if _uses_tool_default(ranking):
        return _default_bump_text(ranking)
    pins = _get(assumptions, "supply_pins", "pins")
    on_top = [p for p in pins or [] if p.get("n_top_shapes")]
    if assumptions["bump"] or not on_top:
        return NA
    names = ", ".join(p.get("name", NA) for p in on_top)
    return f"its own power pin ({names}); {_points_text(ranking)}"


def _activity(ranking) -> str:
    return "default switching activity" if _get(ranking, "design", "activity_scale") == 1 else NA


def _checks(ranking) -> dict:
    return {c["id"]: c for c in _get(ranking, "checks") or [] if "id" in c}


def _short(label: str) -> str:
    return label.rpartition("/")[2]


def pin_link_limit(designs: list) -> str:
    found = {}
    for d in designs:
        match = re.search(r"reviewer's one-off check: ([^)]*)\)", _get(_checks(d["ranking"]), "A1b", "detail") or "")
        if match:
            found = {name: share for share, name in re.findall(r"([0-9.]+)% on (\w+)", match.group(1))}
            break
    head = "The links from the power grid down to the cell pins are not in the tool's report and are not ranked."
    tail = "so the worst wire on this page may not be the most stressed metal."
    if not found:
        return f"{head} A figure for how much current they carry is {NA}, {tail}"
    shares = ", ".join(f"{share}% on {name}" for name, share in found.items())
    unchecked = [_short(d["label"]) for d in designs if _short(d["label"]) not in found]
    if unchecked:
        shares += f"; not checked on {', '.join(unchecked)}"
    return (f"{head} A one-off independent solve found the largest of them carries about as much current as the worst wire "
            f"shown here ({shares}), {tail}")


def _limits_section(designs: list) -> str:
    platforms = {str(_get(d["ranking"], "design", "name") or "").partition("/")[0] for d in designs}
    if len(platforms) == 1 and "" not in platforms:
        side = f"Current densities can be set side by side: same technology ({platforms.pop()}) and same units."
    else:
        side = "Whether these designs share one technology is not available, so do not set their current densities side by side."
    items = [
        "This is a relative ranking only: it gives no lifetimes, it is not signoff, and it applies no current limits.",
        "Wear order is relative within one design. It must not be compared across designs.",
        side,
        "No design is shown to be more reliable than another: the loads are assumed activity, not measured use, and power gets in differently.",
        *(f"{d['label']}: {_activity(d['ranking'])}; power enters by: {power_entry(d['ranking'])}." for d in designs),
        "The temperature pattern is a what-if, not a measured temperature.",
        "The check that via currents add up uses PDNSim's own circuit, so it is not an independent check of the tool.",
        "Metal inside cells is not ranked.",
    ]
    return (f"<h2>Read this first</h2><p class='callout'>{esc(pin_link_limit(designs))}</p>"
            "<ul class='limits'>" + "".join(f"<li>{esc(t)}</li>" for t in items) + "</ul>")


def check_status(check) -> str:
    if check is None:
        return NA
    if check.get("passed") is False:
        return "fail"
    if check.get("id") == PLANNED_CHECK:
        detail = check.get("detail") or ""
        if "is not met" in detail:
            return "reported: planned check not met"
        return "reported: planned check met" if "is met" in detail else NA
    if check.get("status"):
        return check["status"]
    if "passed" not in check:
        return NA
    return "pass" if check["passed"] is True else "reported"


def _scroll(table: str) -> str:
    return f"<p class='hint'>Scroll sideways to see the whole table &rarr;</p><div class='t'>{table}</div>"


def _joined(items: list) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def planned_check_note(designs: list) -> str:
    """Footnote for the designs whose first-planned match share was not reached."""
    planned, matched, rest = [], [], []
    for d in designs:
        detail = _get(_checks(d["ranking"]), PLANNED_CHECK, "detail") or ""
        if "is not met" not in detail:
            continue
        need = re.search(r"at least ([0-9.]+)% of segments", detail)
        share = re.search(r"definition \(([0-9.]+)%\)", detail)
        links = re.search(r"about ([0-9.]+)% of rows", detail)
        planned.append(f"{need.group(1)}%" if need else NA)
        matched.append(f"{share.group(1) + '%' if share else NA} ({_short(d['label'])})")
        rest.append(f"{links.group(1)}%" if links else NA)
    return (f"Before seeing the data we planned to require that {', '.join(dict.fromkeys(planned))} of the tool's report rows "
            f"match a ranked wire or via. Only {_joined(matched)} do, because the rest (about {_joined(rest)}) are short links "
            "inside cell pins, which this study does not rank. We report the planned check rather than drop it; the checks of "
            "matched via currents and of listed pin links, above, replaced it.")


def _check_rows(designs: list):
    checks = [_checks(d["ranking"]) for d in designs]
    ids = list(CHECK_NAMES) + sorted({i for c in checks for i in c} - set(CHECK_NAMES))
    body, notes, planned_mark = "", [], None
    for check_id in ids:
        title = next((c[check_id].get("title") for c in checks if check_id in c), None) or f"name {NA}"
        plain = CHECK_NAMES.get(check_id, title)
        name = esc(plain)
        if check_id == "A1b":
            notes.append("This does not cover the links from the power grid down to the cell pins, which are not in the tool's "
                         "report.")
            name += f" [{len(notes)}]"
        cells = ""
        for d, own in zip(designs, checks):
            status = check_status(own.get(check_id))
            mark, css = "", ""
            if status in ("fail", "not computed"):
                notes.append(f"{plain}, {d['label']}: {own[check_id].get('detail') or NA}")
                mark, css = f" [{len(notes)}]", " class='flag'"
            elif status.endswith("not met"):
                if planned_mark is None:
                    notes.append(planned_check_note(designs))
                    planned_mark = len(notes)
                mark = f" [{planned_mark}]"
            cells += f"<td{css}>{esc(status)}{mark}</td>"
        body += f"<tr><th>{name} <small>({esc(check_id)})</small></th>{cells}</tr>"
    nameless = [any("id" not in c for c in _get(d["ranking"], "checks") or []) for d in designs]
    if any(nameless):
        body += "<tr><th>Check without an identifier</th>" + "".join(f"<td>{NA if n else '—'}</td>" for n in nameless) + "</tr>"
    return body, notes


def _die_text(ranking) -> str:
    die = _get(ranking, "design", "die_um")
    return NA if die is None else f"{die[2] - die[0]:.1f} x {die[3] - die[1]:.1f} um"


def _worst_text(ranking, kind: str) -> str:
    units = _units(ranking, kind)
    if units is None:
        return NA
    top = units[0]
    return f"{_fmt(top.get('j_ma_cm2'), '.4g', ' MA/cm²')} on {top.get('layer', NA)}"


def _count_text(ranking, kind: str) -> str:
    units = _units(ranking, kind)
    return NA if units is None else str(len(units))


def _summary_section(designs: list) -> str:
    rows = [
        ("Die size", _die_text),
        ("Total power", lambda r: _fmt(_get(r, "design", "power_source", "watts"), ".4g", " mW", 1000)),
        ("Supply current", lambda r: _fmt(_get(r, "design", "total_current_a"), ".4g", " mA", 1000)),
        ("How power enters", power_entry),
        ("Wires ranked", lambda r: _count_text(r, "wire")),
        ("Vias ranked", lambda r: _count_text(r, "via")),
        ("Worst wire J", lambda r: _worst_text(r, "wire")),
        ("Worst via J", lambda r: _worst_text(r, "via")),
    ]
    body = "".join(
        f"<tr><th>{name}</th>" + "".join(f"<td>{esc(value(d['ranking']))}</td>" for d in designs) + "</tr>"
        for name, value in rows
    )
    check_body, notes = _check_rows(designs)
    head = "".join(
        f"<th>{esc(d['label'])} ({esc(_get(d['ranking'], 'design', 'net') or 'net ' + NA)})</th>" for d in designs
    )
    footnotes = "".join(f"<li>{esc(t)}</li>" for t in notes)
    return ("<h2>Summary</h2>" + _scroll(f"<table id='summary'><tr><th></th>{head}</tr>{body}{check_body}</table>")
            + f"<p class='mut'>Check results: {esc(LEGEND)}</p><ol class='notes'>{footnotes}</ol>")


def _chart_section(designs: list) -> str:
    values = []
    for d in designs:
        pair = []
        for kind in KINDS:
            units = _units(d["ranking"], kind)
            pair.append(None if units is None else units[0].get("j_ma_cm2"))
        values.append(pair)
    top = max((v for pair in values for v in pair if v is not None), default=0)
    left, base, height, group, bar = 44, 240, 200, 104, 40
    width = left + group * len(designs)
    parts = [
        f"<line class='axis' x1='{left}' y1='{base - height - 10}' x2='{left}' y2='{base}'/>",
        f"<line class='axis' x1='{left}' y1='{base}' x2='{width}' y2='{base}'/>",
        f"<text x='{left - 6}' y='{base + 4}' text-anchor='end'>0</text>",
        f"<text x='12' y='{base - height / 2}' text-anchor='middle' transform='rotate(-90 12 {base - height / 2})'>"
        "Current density (MA/cm²)</text>",
    ]
    if top:
        parts.append(f"<text x='{left - 4}' y='{base - height + 4}' text-anchor='end'>{top:.2g}</text>")
    for i, (d, pair) in enumerate(zip(designs, values)):
        start = left + group * i
        for k, (kind, value) in enumerate(zip(KINDS, pair)):
            x = start + 10 + (bar + 4) * k
            middle = x + bar / 2
            if value is None:
                parts.append(f"<text x='{middle}' y='{base - 8}' text-anchor='start' "
                             f"transform='rotate(-90 {middle} {base - 8})'>{NA}</text>")
                continue
            h = value / top * height
            parts.append(f"<rect class='{kind}' x='{x}' y='{base - h:.2f}' width='{bar}' height='{h:.2f}'/>"
                         f"<text x='{middle}' y='{base - h - 6:.2f}' text-anchor='middle'>{value:.4g}</text>")
        parts.append(f"<text x='{start + group / 2}' y='{base + 20}' text-anchor='middle'>{esc(_short(d['label']))}</text>")
    return (
        "<h2>Worst wire and worst via current density</h2>"
        "<p class='mut'><span class='key wire'></span> worst wire <span class='key via'></span> worst via</p>"
        f"<svg viewBox='0 0 {width} {base + 30}' role='img' "
        f"aria-label='Worst wire and via current density per design'>{''.join(parts)}</svg>"
        "<p class='mut'>Higher current density here does not make a design less reliable; see Read this first.</p>"
    )


def _tie_marks(units: list) -> list:
    """Per unit, the number of its group of equal J (numbered from the top), or None when no other unit shares its J."""
    marks, group = [None] * len(units), 0
    for i in range(1, len(units)):
        if _same_j(units[i - 1].get("j_ma_cm2"), units[i].get("j_ma_cm2")):
            if marks[i - 1] is None:
                group += 1
                marks[i - 1] = group
            marks[i] = marks[i - 1]
    return marks


def _location(unit) -> str:
    x, y = unit.get("x"), unit.get("y")
    return NA if x is None or y is None else f"{x:.2f}, {y:.2f}"


def _near_ranks(units: list, unit) -> list:
    """Ranks of the units whose J differs from this one's by less than NEAR_PCT without being equal to it."""
    j = unit.get("j_ma_cm2")
    if j is None:
        return []
    return [u["rank"] for u in units if u.get("j_ma_cm2") is not None and not _same_j(j, u["j_ma_cm2"])
            and abs(j - u["j_ma_cm2"]) < max(j, u["j_ma_cm2"]) * NEAR_PCT / 100]


def _ranges(ranks: list) -> str:
    spans = []
    for r in ranks:
        if spans and r == spans[-1][1] + 1:
            spans[-1][1] = r
        else:
            spans.append([r, r])
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in spans)


def _top_row(units: list, unit, mark) -> str:
    near = _near_ranks(units, unit)
    css = " class='near'" if near else ""
    return (f"<tr{css}><td>{unit['rank']}</td><td>{esc(unit.get('layer', NA))}</td><td>{_location(unit)}</td>"
            f"<td>{_fmt(unit.get('current_a'), '.4g', '', 1000)}</td><td>{_fmt(unit.get('j_ma_cm2'), '.4g')}</td>"
            f"<td>{'' if mark is None else f'tie {mark}'}</td><td>{f"{'rank' if len(near) == 1 else 'ranks'} {_ranges(near)}" if near else ''}</td></tr>")


def _top_table(design: dict, index: int, kind: str) -> str:
    heading = f"<h3>{esc(design['label'])}: worst {PLURAL[kind]}</h3>"
    units = _units(design["ranking"], kind)
    if units is None:
        return f"{heading}<p>{NA}</p>"
    marks = _tie_marks(units)
    rows = "".join(_top_row(units, u, mark) for u, mark in list(zip(units, marks))[:TOP_N])
    note = ""
    if len(units) > TOP_N and marks[TOP_N - 1] is not None and marks[TOP_N - 1] == marks[TOP_N]:
        size = marks.count(marks[TOP_N - 1])
        note = (f"<p class='flag'>Place {TOP_N} falls inside a tie: {size} {PLURAL[kind]} share "
                f"{_fmt(units[TOP_N - 1].get('j_ma_cm2'), '.4g', ' MA/cm²')}, so which of them are listed is arbitrary.</p>")
    table = (f"<table id='top-{kind}-{index}'><tr><th>Rank</th><th>Layer(s)</th><th>Location x, y (um)</th>"
             f"<th>Current (mA)</th><th>J (MA/cm²)</th><th>Equal J</th><th>Within {NEAR_PCT:g}%, not equal</th></tr>{rows}</table>")
    return heading + _scroll(table) + note


def _top_section(designs: list) -> str:
    return (
        f"<h2>The {TOP_N} most stressed wires and vias</h2>"
        "<p class='mut'>Rows with the same tie number have equal J, so their order means nothing. Vias stacked on top of each "
        f"other often share one current density, so they come as tied groups. Rows within {NEAR_PCT:g}% of each other are also "
        "effectively interchangeable: they are shaded, and the last column names the ranks they are close to.</p>"
        + "".join(_top_table(d, i, k) for i, d in enumerate(designs) for k in KINDS)
    )


def temperature_counts(ranking, kind: str):
    """(scenarios with the same worst unit, scenarios, smallest spread with a change or None); None if not recorded."""
    scenarios = _get(ranking, "scenarios")
    if scenarios is None:
        return None
    rows = [(s.get("dt_c"), _get(s, "classes", kind, "changed")) for s in scenarios]
    if any(dt is None or changed is None for dt, changed in rows):
        return None
    warm = [(dt, changed) for dt, changed in rows if dt > 0]
    if not warm:
        return None
    return (sum(not changed for _, changed in warm), len(warm), min((dt for dt, changed in warm if changed), default=None))


def near_tie_text(ranking, kind: str) -> str:
    """How far the next lower J is below the worst, from this ranking's own units."""
    js = [u.get("j_ma_cm2") for u in _units(ranking, kind) or []]
    if not js or None in js:
        return NA
    top = max(js)
    lower = [j for j in js if not _same_j(j, top)]
    if not lower:
        return "No unit has a lower J."
    margin = (1 - max(lower) / top) * 100
    word = "Nearly tied" if margin < NEAR_PCT else "Not nearly tied"
    return f"{word}: the next lower J is {margin:.2g}% below the worst."


def _small_die_notes(designs: list) -> str:
    """The run report's own remark where a die is too small for its temperature spread to be measured."""
    out = ""
    for d in designs:
        spreads = [s["dt_c"] for s in _get(d["ranking"], "scenarios") or [] if "dt_c" in s]
        for answer in _get(d["ranking"], "answers") or []:
            if answer.startswith("This die is ") and spreads:
                out += (f"<p class='flag'>{esc(d['label'])}: {esc(answer)} A {max(spreads):g} °C difference across a die "
                        "this small is very unlikely (a judgment, not computed here).</p>")
    return out


def _temperature_section(designs: list) -> str:
    rows = ""
    for d in designs:
        for kind in KINDS:
            counts = temperature_counts(d["ranking"], kind)
            if counts is None:
                same, first = NA, NA
            else:
                same = f"{counts[0]} of {counts[1]} scenarios"
                first = "no change in the tested range" if counts[2] is None else f"{counts[2]:g} °C"
            rows += (f"<tr><td>{esc(d['label'])}</td><td>{kind}</td><td>{same}</td><td>{first}</td>"
                     f"<td>{esc(near_tie_text(d['ranking'], kind))}</td></tr>")
    return (
        "<h2>What temperature changes</h2>"
        "<p>If the whole chip is at one temperature, the order from Black's equation is the same as the current density order. "
        "So only the scenarios with a temperature spread across the die, shown here, add anything to the tables above. "
        "The spread is how much hotter the hottest spot of the made-up pattern is than the base temperature.</p>"
        + _scroll("<table id='temperature'><tr><th>Design</th><th>Kind</th><th>Worst unit stays the same in</th>"
                  f"<th>Smallest spread that changes it</th><th>Gap below the worst</th></tr>{rows}</table>")
        + _small_die_notes(designs)
    )


def _verdict_text(pair_class) -> str:
    same = _get(pair_class, "worst_same")
    if same is None:
        return NA
    if same:
        return "same"
    margins = [m for m in (pair_class.get("margin_ref_pct"), pair_class.get("margin_other_pct")) if m is not None]
    if margins and min(margins) < em_compare.NEAR_TIE_PCT:
        return f"changed between near-tied groups ({min(margins):.2f}% apart)"
    return "changed"


def _kept_text(pair, kind: str) -> str:
    kept, shown = _get(pair, "supply_answer", "classes", kind, "kept"), _get(pair, "supply_answer", "classes", kind, "shown")
    return NA if kept is None or shown is None else f"{kept} of {shown}"


def _run_cells(run) -> str:
    return (f"<td>{_fmt(_get(run, 'sources', 'total'), 'd')}</td>"
            f"<td>{_fmt(_get(run, 'ir_summary', 'drop_pct'), '.2f', '%')}</td>")


def _layout_name(run) -> str:
    supply = _get(run, "supply")
    if supply is None:
        return NA
    if supply != "bumps":
        return LAYOUT_NAME.get(supply, supply)
    name = (f"assumed bumps, {_fmt(run.get('bump_pitch_um'), 'g', ' um')} pitch and "
            f"{_fmt(run.get('bump_size_um'), 'g', ' um')} size")
    return name + (f", bump interval {run['bump_interval']}" if "bump_interval" in run else "")


def comparison_matches(design: dict) -> bool:
    """Whether the comparison has this design's --base run as its reference and compares like with like."""
    compare, ranking = design["compare"], design["ranking"]
    reference, runs = _get(compare, "reference"), _get(compare, "runs") or []
    ref_run = next((r for r in runs if r.get("dir") == reference), None)
    if ranking is None or reference is None or ref_run is None or ref_run.get("supply") != "design":
        return False
    if _stored_path(reference) != os.path.realpath(design["base_dir"]):
        return False
    wanted = tuple(_get(ranking, "design", key) for key in ("name", "net", "activity_scale"))
    return all(tuple(r.get(key) for key in ("design", "net", "activity_scale")) == wanted for r in runs)


def _warning_text(warning: str, runs: list) -> str:
    names = {os.path.basename(os.path.normpath(r["dir"])): _layout_name(r) for r in runs if "dir" in r}
    folder, separator, text = warning.partition(": ")
    return f"Layout '{names[folder]}': {text}" if separator and folder in names else warning


def _absent_notes(pair, run) -> list:
    """Why a top place can be lost to a unit the reference does not rank, in plain words."""
    out = []
    for kind in KINDS:
        absent = _get(pair, "supply_answer", "classes", kind, "n_other_top_absent_in_ref")
        shown = _get(pair, "supply_answer", "classes", kind, "shown")
        if not absent or shown is None:
            continue
        one = absent == 1
        out.append(f"<p class='mut'>In the layout '{esc(_layout_name(run))}', {absent} of the {shown} most stressed {kind}s "
                   f"{'was' if one else 'were'} not ranked in the reference run, where {'it' if one else 'they'} carried no "
                   f"measurable current. {'It takes' if one else 'They take'} {'a place' if one else 'places'} in this "
                   f"layout's top {shown}, and the order agreement leaves {'it' if one else 'them'} out, because it compares "
                   f"only {kind}s ranked in both runs.</p>")
    return out


def _logged_nopin_note(design: dict, runs: list) -> list:
    name, bump = _get(design["ranking"], "design", "name"), design.get("nopin_bump")
    pattern = (_get(bump, "x_pitch_um"), _get(bump, "size_um"))
    if name not in LOGGED_NOPIN or pattern != DEFAULT_BUMP or not any(_get(r, "supply") == "nopin" for r in runs):
        return []
    return [f"<p>On {esc(name)}, the pin-removed layout (the tool's default bumps, {DEFAULT_BUMP[0]} um pitch and "
            f"{DEFAULT_BUMP[1]} um size) {LOGGED_NOPIN[name]} (taken from the project's development log, not from the files "
            "read for this page).</p>"]


def _supply_block(design: dict, index: int) -> str:
    heading = f"<h3>{esc(design['label'])}</h3>"
    compare = design["compare"]
    if not _get(compare, "pairs"):
        return f"{heading}<p>{NA}</p>"
    if not comparison_matches(design):
        return f"{heading}<p class='flag'>{NOT_MATCHING}</p>"
    runs = {r.get("dir"): r for r in compare["runs"]}
    reference = runs[compare["reference"]]
    ref_name = "tool default (no power pin)" if _uses_tool_default(design["ranking"]) else _layout_name(reference)
    rows = f"<tr><td>{esc(ref_name)} (reference)</td>{_run_cells(reference)}" + "<td>—</td>" * 6 + "</tr>"
    others, explanations = [], []
    for pair in compare["pairs"]:
        run = runs.get(pair.get("other"))
        others.append(run)
        cells = "".join(f"<td>{_kept_text(pair, k)}</td>" for k in KINDS)
        cells += "".join(f"<td>{_fmt(_get(pair, 'classes', k, 'spearman'), '.3f')}</td>" for k in KINDS)
        cells += "".join(f"<td>{_verdict_text(_get(pair, 'classes', k))}</td>" for k in KINDS)
        rows += f"<tr><td>{esc(_layout_name(run))}</td>{_run_cells(run)}{cells}</tr>"
        explanations += _absent_notes(pair, run)
    notes = [f"<p class='flag'>{esc(_warning_text(w, compare['runs']))}</p>" for w in _get(compare, "warnings") or []]
    for run in [reference, *others]:
        for check_id in ("A1a", "A2"):
            status = _get(run, "checks", check_id)
            if status != "pass":
                shown = NA if status is None else "fail" if status == "FAIL" else status
                notes.append(f"<p class='flag'>{esc(CHECK_NAMES[check_id])}, layout '{esc(_layout_name(run))}': {esc(shown)}.</p>")
    total = _number(_get(reference, "sources", "total"))
    if total is not None and _all_top_points_supplied(design["ranking"]):
        notes.append(f"<p>In the reference run every top-layer point is already a supply point, so {esc(design['label'])} has "
                     f"only {total} possible supply points.</p>")
    notes += _logged_nopin_note(design, others)
    table = (f"<table id='supply-{index}'><tr><th>Layout</th><th>Supply points</th><th>Worst IR drop</th>"
             f"<th>Top {TOP_N} wires kept</th><th>Top {TOP_N} vias kept</th><th>Wire order agreement</th><th>Via order agreement</th>"
             f"<th>Worst wire</th><th>Worst via</th></tr>{rows}</table>")
    return heading + _scroll(table) + "".join(explanations + notes)


def _supply_section(designs: list) -> str:
    return (
        "<h2>What if power came in somewhere else?</h2>"
        "<p>Each design was analysed again with the same loads and a made-up supply layout, then compared with its own "
        "reference run. These are what-ifs, not real pad or bump layouts.</p>"
        "<ul><li>As designed: the supply described in the summary table.</li>"
        "<li>Tool default (no power pin): the design declares no power pin, so its reference run already uses the tool's "
        "default bump.</li>"
        "<li>Own power pin removed: PDNSim then assumes its own bump pattern.</li>"
        "<li>Points near the quarter centres: supply points on the top metal layer, near the centre of each quarter of the die; "
        "any power pin of the design is removed. Points that land on the same spot are merged, so there can be fewer than "
        "four.</li></ul>"
        f"<p class='mut'>Top {TOP_N} kept is how many of the reference run's worst {TOP_N} are still in the worst {TOP_N}. "
        "Order agreement (Spearman) compares the whole ordering: 1 is the same order, 0 is no relation, -1 is exactly reversed.</p>"
        f"<p class='mut'>A warning appears where the worst IR drop is above {em_ranking.HIGH_DROP_PCT}%. That line is a judgment "
        "call; typical voltage drop budgets are tighter, so a lower value on this page is not endorsed.</p>"
        + "".join(_supply_block(d, i) for i, d in enumerate(designs))
    )


STYLE = """
:root { color-scheme: light dark; --bg: #fcfcfb; --surface: #ffffff; --border: #e5e4df; --text: #0b0b0b; --mut: #52514e;
  --wire: #2a78d6; --via: #c9780a; --flag: #b02a2a; --near: #fff1c2; }
@media (prefers-color-scheme: dark) { :root { --bg: #1a1a19; --surface: #242321; --border: #38372f; --text: #ffffff;
  --mut: #c3c2b7; --wire: #3987e5; --via: #e89a35; --flag: #ff8a80; --near: #4a401c; } }
body { margin: 0 auto; max-width: 62rem; padding: 24px 16px 48px; background: var(--bg); color: var(--text);
  font: 15px/1.55 system-ui, sans-serif; }
h2 { border-bottom: 1px solid var(--border); padding-bottom: 8px; margin-top: 44px; }
.mut, dd { color: var(--mut); }
.callout { border: 2px solid var(--flag); border-radius: 10px; padding: 12px 18px; font-weight: 600; }
.limits { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 12px 18px 12px 34px; }
.t { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; min-width: 34rem; font-size: 0.88rem; font-variant-numeric: tabular-nums; }
th, td { border-bottom: 1px solid var(--border); padding: 6px 8px; text-align: left; vertical-align: top; }
.flag { color: var(--flag); font-weight: 600; }
.notes { font-size: 0.85rem; color: var(--mut); }
svg { display: block; width: 100%; max-width: 34rem; height: auto; }
svg text { fill: var(--text); font-size: 12px; }
svg .axis { stroke: var(--mut); }
svg rect.wire { fill: var(--wire); }
svg rect.via { fill: var(--via); }
.key { display: inline-block; width: 12px; height: 12px; margin-left: 12px; }
.key.wire { background: var(--wire); }
.key.via { background: var(--via); }
dt { font-weight: 600; margin-top: 10px; }
dd { margin: 2px 0 0; }
tr.near td { background: var(--near); }
.hint { display: none; font-size: 0.8rem; color: var(--mut); margin: 4px 0; }
@media (max-width: 576px) { .hint { display: block; } }
"""


def build_html(designs: list) -> str:
    glossary = "".join(f"<dt>{esc(k)}</dt><dd>{esc(v)}</dd>" for k, v in GLOSSARY)
    return "".join(
        [
            "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
            "<meta name='viewport' content='width=device-width, initial-scale=1'>",
            f"<title>Power grid wear ranking overview</title><style>{STYLE}</style></head><body>",
            "<h1>Power grid wear ranking: overview of three designs</h1>",
            _limits_section(designs),
            _summary_section(designs),
            _chart_section(designs),
            _top_section(designs),
            _temperature_section(designs),
            _supply_section(designs),
            f"<h2>Glossary</h2><dl>{glossary}</dl>",
            "</body></html>",
        ]
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output HTML file")
    ap.add_argument("--base", nargs=len(DESIGNS), default=BASE_DIRS, help="the three run folders holding ranking.json")
    ap.add_argument("--supply", nargs=len(DESIGNS), default=SUPPLY_DIRS,
                    help="the three supply comparison folders holding compare.json, in the same design order")
    args = ap.parse_args(argv)
    em_core.refuse_protected(args.out, "--out")
    page = build_html(load_designs(args.base, args.supply))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"[em] wrote {args.out}")


if __name__ == "__main__":
    main()
