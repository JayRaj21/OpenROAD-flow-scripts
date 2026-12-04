"""
Collect what the electromigration ranking needs for one routed design:
  em.rpt          current in every power-grid resistor (PDNSim, analyze_power_grid -enable_em)
  ir_report.txt   PDNSim's own summary (total power, supply voltage); power is computed with the design's
                  clock constraints (6_final.sdc) and default switching activity
  power_report.txt  report_power with 9 digits; its Total row is what the current is computed from
  geometry.json   power wire rectangles, via cuts and the net's own block pins (shapes) from the routed database
  sources.txt     PDNSim's supply points (voltage-source lines of write_pg_spice)
  vsrc.loc        supply points given to PDNSim (--supply quad only)
  via_flow.csv    direction of the current in every via, from a solve of PDNSim's exported circuit (em_solve.py)
  solve.json      summary of that solve (solve.log holds its messages)
  stub.lib, stub.json, stub.log
                  sky130hd only: zero-power liberty entries for the cells that have none, which they are, and the database's
                  resistance of one via cut per cut layer
  load_signs.json sky130hd only: how many loads of the exported circuit are positive, negative and zero

From flow/ (needs Docker; reads results/ and platforms/ read-only):
  python3 util/ml/congestion/reliability/extract_em_segments.py --design nangate45/gcd

Output goes to util/ml/congestion/experiments/em/<platform>_<design>_<tag>[_<NET>][_act<scale>][_nopin|_quad|_bumps<P>s<S>[_i<N>]]/ (the net
suffix is left off for VDD, the scale suffix for 1, the supply suffix for the design's own supply). --net VSS analyses
the ground grid; --activity-scale S multiplies the input switching activity of the power report by S (default 0.1,
duty 0.5). --supply nopin removes the net's own block pins in memory before the analysis (PDNSim then uses its default
bump pattern); --supply quad also gives PDNSim one supply point near each die quadrant centre; --supply bumps also tells
PDNSim the bump pitch and size (--bump-pitch, --bump-size, um) and fails unless PDNSim reports them back (--bump-interval N
also passes PDNSim's -bump_interval). All three are
what-if layouts; the database is never written back. --supply nopin is refused (and its files removed) when the design has no such pin,
since it would repeat the design's own run. A directory that holds a different run is never overwritten.
nangate45 and sky130hd are set up: their technology files give metal thickness. On sky130hd write_pg_spice stops with an
error while a cell in the design has no liberty entry (taps and fillers), so a stub liberty giving those cells zero power is
read after the platform's. If the circuit export or its solve still fails there, the extraction finishes without
sources.txt, via_flow.csv and solve.json and meta.json records why. No setRC file is sourced.
"""

import argparse
import json
import os
import re
import subprocess
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
IMAGE = os.environ.get("OR_IMAGE", "openroad/orfs-ml:latest")
PLATFORMS = {
    "nangate45": {
        "lib": "lib/NangateOpenCellLibrary_typical.lib",
        "tech_lef": "lef/NangateOpenCellLibrary.tech.lef",
        "voltage": 1.1,
        "dbu": 2000,
        "nets": {"VDD": 1.1, "VSS": 0.0},
    },
    "sky130hd": {
        "lib": "lib/sky130_fd_sc_hd__tt_025C_1v80.lib",
        "tech_lef": "lef/sky130_fd_sc_hd.tlef",
        "voltage": 1.8,
        "dbu": 1000,
        "nets": {"VDD": 1.8, "VSS": 0.0},
        "pin_layer": "met1",
        "stub_liberty": True,
        "solve_may_fail": True,
    },
}
DEFAULT_ACTIVITY = 0.1
DEFAULT_DUTY = 0.5
SUPPLY_SUFFIX = {"design": "", "nopin": "_nopin", "quad": "_quad", "bumps": "_bumps"}
VSRC_SIZE_UM = 1.0  # a point snaps to the nearest top-layer node; this size window keeps it to one node
OUTPUT_FILES = ("em.rpt", "ir_report.txt", "power_report.txt", "geometry.json", "geometry.log", "meta.json", "ranking.json", "report.html",
                "run.tcl", "sources.txt", "vsrc.loc", "via_flow.csv", "solve.json", "solve.log",
                "stub.lib", "stub.json", "stub.log", "load_signs.json")
SOLVE_FILES = ("sources.txt", "via_flow.csv", "solve.json")
EXPORT_FAILED = "[em] circuit export failed:"
LIBERTY_CELL = re.compile(r'^\s*cell\s*\(\s*"?([^")\s]+)"?\s*\)', re.M)
_OPENROAD = "B=$(command -v openroad || echo /OpenROAD-flow-scripts/tools/install/OpenROAD/bin/openroad); "


def extract_geometry(odb_path: str, net_name: str, out_path: str) -> None:
    """Runs inside OpenROAD (`openroad -python`)."""
    import odb

    db = odb.dbDatabase.create()
    odb.read_db(db, odb_path)
    block = db.getChip().getBlock()
    dbu = block.getDbUnitsPerMicron()
    die = block.getDieArea()
    wires, vias = [], []
    net = block.findNet(net_name)
    for swire in net.getSWires():
        for box in swire.getWires():
            if not box.isVia():
                wires.append([box.getTechLayer().getName(),
                              box.xMin() / dbu, box.yMin() / dbu, box.xMax() / dbu, box.yMax() / dbu])
                continue
            via = box.getTechVia() or box.getBlockVia()
            cuts = [b for b in via.getBoxes() if str(b.getTechLayer().getType()) == "CUT"]
            metals = sorted(b.getTechLayer().getName() for b in via.getBoxes() if str(b.getTechLayer().getType()) != "CUT")
            area = sum((b.xMax() - b.xMin()) * (b.yMax() - b.yMin()) for b in cuts) / dbu**2
            vias.append({"name": via.getName(), "x": (box.xMin() + box.xMax()) / 2 / dbu,
                         "y": (box.yMin() + box.yMax()) / 2 / dbu, "n_cuts": len(cuts),
                         "cut_area_um2": area, "metals": metals})
    pins = []
    for bterm in block.getBTerms():
        bnet = bterm.getNet()
        if bnet is None or bnet.getName() != net_name:
            continue
        shapes = [[b.getTechLayer().getName(), b.xMin() / dbu, b.yMin() / dbu, b.xMax() / dbu, b.yMax() / dbu]
                  for bpin in bterm.getBPins() for b in bpin.getBoxes()]
        pins.append({"name": bterm.getName(), "shapes": shapes})
    with open(out_path, "w") as f:
        json.dump({"die": [die.xMin() / dbu, die.yMin() / dbu, die.xMax() / dbu, die.yMax() / dbu],
                   "net": net_name, "sig_type": str(net.getSigType()), "wires": wires, "vias": vias, "pins": pins}, f)
    print(f"[em] geometry: {len(wires)} wire shapes, {len(vias)} vias, {len(pins)} pins -> {out_path}")


def stub_liberty(lib_text: str, masters: dict) -> str:
    """A liberty giving zero power to `masters` (name -> [(pin, signal type, direction)]), with the header of `lib_text`."""
    header = lib_text[: LIBERTY_CELL.search(lib_text).start()]
    header = re.sub(r'library\s*\("[^"]*"\)', 'library ("em_zero_power_stub")', header, count=1)
    cells = []
    for name, pins in sorted(masters.items()):
        body = []
        for pin, sig_type, direction in sorted(pins):
            if sig_type not in ("POWER", "GROUND"):
                body.append(f'pin ("{pin}") {{ direction : "{direction.lower()}"; }}')
                continue
            block = re.search(r'pg_pin\s*\("%s"\)\s*\{[^{}]*\}' % re.escape(pin), lib_text)
            if not block:
                raise ValueError(f"the platform library has no pg_pin {pin!r} to copy for {name}")
            # the related bias pin may not exist on this cell
            body.append(re.sub(r"\n\s*related_bias_pin[^\n]*", "", block.group(0)))
        cells.append(f'    cell ("{name}") {{\n        cell_leakage_power : 0.0;\n        ' + "\n        ".join(body) + "\n    }\n")
    return header + "".join(cells) + "}\n"


def write_stub(odb_path: str, lib_path: str, out_path: str, summary_path: str) -> None:
    """Runs inside OpenROAD (`openroad -python`)."""
    import odb

    with open(lib_path) as f:
        lib_text = f.read()
    known = set(LIBERTY_CELL.findall(lib_text))
    db = odb.dbDatabase.create()
    odb.read_db(db, odb_path)
    masters, instances = {}, 0
    for inst in db.getChip().getBlock().getInsts():
        master = inst.getMaster()
        if master.getName() in known:
            continue
        instances += 1
        masters[master.getName()] = [(t.getName(), str(t.getSigType()), str(t.getIoType())) for t in master.getMTerms()]
    with open(out_path, "w") as f:
        f.write(stub_liberty(lib_text, masters))
    cuts = {layer.getName(): layer.getResistance() for layer in db.getTech().getLayers() if str(layer.getType()) == "CUT"}
    with open(summary_path, "w") as f:
        json.dump({"masters": sorted(masters), "instances": instances, "cut_resistance_ohm": cuts}, f)
    print(f"[em] stub liberty: {len(masters)} cells, {instances} instances -> {out_path}")


def write_load_signs(netlist_path: str, out_path: str) -> None:
    """Runs in the container with python3: the counts that tell why a solve refused the loads."""
    sys.path.insert(0, _HERE)
    import em_solve

    loads = em_solve.parse_pg_spice(netlist_path)["I"].values()
    with open(out_path, "w") as f:
        json.dump({"positive": sum(a > 0 for a in loads), "negative": sum(a < 0 for a in loads), "zero": sum(a == 0 for a in loads)}, f)


def solve_failure(out_dir: str):
    """Why the folder has no usable circuit export and solve, or None."""
    with open(os.path.join(out_dir, "ir_report.txt")) as f:
        for line in f:
            if line.startswith(EXPORT_FAILED):
                return f"PDNSim's circuit export (write_pg_spice) failed: {line[len(EXPORT_FAILED):].strip()}"
    missing = [name for name in SOLVE_FILES if not os.path.exists(os.path.join(out_dir, name))]
    if not missing:
        return None
    log = os.path.join(out_dir, "solve.log")
    last = _tail(log, 1) if os.path.exists(log) and os.path.getsize(log) else "no message"
    return f"the circuit solve wrote no {', '.join(missing)}: {last}"


def write_vsrc(geometry_path: str, net_voltage: float, out_path: str) -> None:
    """Runs in the container with python3: one supply point per die quadrant, as lines `x,y,size,voltage` in um."""
    sys.path.insert(0, _HERE)
    import em_core

    points = em_core.quad_points(em_core.read_json(geometry_path))
    with open(out_path, "w") as f:
        f.writelines(f"{x:.4f},{y:.4f},{VSRC_SIZE_UM:g},{net_voltage:g}\n" for x, y in points)
    print(f"[em] {len(points)} supply points -> {out_path}")


def _tail(path: str, n: int = 8) -> str:
    if not os.path.exists(path):
        return f"({path} was not written)"
    with open(path) as f:
        return "".join(f.readlines()[-n:]).rstrip()


def bump_line_matches(line: dict, pitch: float, size: float) -> bool:
    wanted = (("x_pitch_um", pitch), ("y_pitch_um", pitch), ("size_um", size))
    return all(line[key] is not None and abs(line[key] - value) <= 1e-4 for key, value in wanted)


def check_bump_lines(ir_text: str, pitch: float, size: float) -> dict:
    """Every PSM-0073 line of PDNSim's messages, and whether all of them report the requested bump pitch and size.

    analyze_power_grid and write_pg_spice each print one, so fewer than two lines is not honoured."""
    pattern = r"x-pitch\s+([0-9.]+)um,\s*y-pitch\s+([0-9.]+)um,\s*and size\s+([0-9.]+)um(?:.*reduction factor of\s+([0-9.]+x))?"
    lines = []
    for text in ir_text.splitlines():
        if "PSM-0073]" not in text:
            continue
        m = re.search(pattern, text)
        values = [float(v) for v in m.groups()[:3]] if m else [None] * 3
        lines.append(dict(zip(("x_pitch_um", "y_pitch_um", "size_um"), values), reduction=(m.group(4) or "") if m else ""))
    return {"lines": lines, "honoured": len(lines) >= 2 and all(bump_line_matches(line, pitch, size) for line in lines)}


def _refuse_bump_args(supply: str, pitch, size, interval=None) -> None:
    if interval is not None:
        if supply != "bumps":
            raise SystemExit(f"--bump-interval applies only to --supply bumps (supply is {supply})")
        if type(interval) is not int or interval <= 0:
            raise SystemExit(f"--bump-interval must be a whole number above 0 (got {interval})")
    if supply != "bumps":
        if pitch is not None or size is not None:
            raise SystemExit(f"--bump-pitch and --bump-size apply only to --supply bumps (supply is {supply})")
        return
    if pitch is None or size is None:
        raise SystemExit("--supply bumps needs both --bump-pitch and --bump-size (um)")
    if not (pitch > 0 and size > 0):
        raise SystemExit(f"--bump-pitch and --bump-size must be above 0 (got {pitch:g} and {size:g})")
    if not (float(pitch).is_integer() and float(size).is_integer()):
        raise SystemExit(f"PDNSim takes whole numbers of um for --bump-pitch and --bump-size (got {pitch:g} and {size:g})")


def default_out_dir(design: str, tag: str, net: str, scale: float, supply: str = "design", bump_pitch=None, bump_size=None,
                    bump_interval=None) -> str:
    name = (design.replace("/", "_") + f"_{tag}" + ("" if net == "VDD" else f"_{net}") + ("" if scale == 1 else f"_act{scale:g}")
            + SUPPLY_SUFFIX[supply] + (f"{bump_pitch:g}s{bump_size:g}" if supply == "bumps" else "")
            + ("" if bump_interval is None else f"_i{bump_interval}"))
    return os.path.join("util", "ml", "congestion", "experiments", "em", name)


def _supply_words(supply: str, pitch, size, interval=None) -> str:
    words = supply if pitch is None else f"{supply} {pitch:g}/{size:g} um"
    return words if interval is None else f"{words} interval {interval}"


def _refuse_other_run(em_core, out_dir: str, design: str, tag: str, net: str, scale: float, supply: str, bump_pitch=None,
                      bump_size=None, bump_interval=None) -> None:
    path = os.path.join(out_dir, "meta.json")
    if not os.path.exists(path):
        return
    old = em_core.read_json(path)
    held = (old.get("design"), old.get("tag"), old.get("net", "VDD"), old.get("activity_scale", 1.0), old.get("supply", "design"),
            old.get("bump_pitch_um"), old.get("bump_size_um"), old.get("bump_interval"))
    if held != (design, tag, net, scale, supply, bump_pitch, bump_size, bump_interval):
        raise SystemExit(
            f"{out_dir} holds {held[0]} {held[1]} net {held[2]} activity scale {held[3]:g} supply {_supply_words(*held[4:])}; "
            f"this run is {design} {tag} net {net} activity scale {scale:g} supply {_supply_words(supply, bump_pitch, bump_size, bump_interval)}. "
            "Give --out-dir for a new directory; nothing was changed."
        )


def _clear_outputs(out_dir: str) -> None:
    for name in OUTPUT_FILES:
        if os.path.exists(os.path.join(out_dir, name)):
            os.remove(os.path.join(out_dir, name))


def _tcl(lib: str, stub: bool, activity_command, net: str, net_voltage: float, supply_commands: list, analyze: str,
         write_spice: str) -> str:
    return (
        f"read_liberty /plat/{lib}\n" + ("read_liberty /out/stub.lib\n" if stub else "")
        + "read_db /design/6_final.odb\nread_spef /design/6_final.spef\nread_sdc /design/6_final.sdc\n"
        + (f"{activity_command}\n" if activity_command else "")
        + "report_power -digits 9 > /out/power_report.txt\n"
        + (f"{supply_commands[0]}\n" if supply_commands else "")
        # PDNSim ignores a voltage set on the ground net (it reports 0 V either way), so none is written for it
        + (f"set_pdnsim_net_voltage -net {net} -voltage {net_voltage}\n" if net_voltage > 0 else "")
        + "".join(f"{command}\n" for command in supply_commands[1:])
        + f"{analyze}\n{write_spice}\nexit\n"
    )


def run_design(design: str, tag: str, net: str, out_dir: str, activity_scale: float = 1.0, supply: str = "design",
               bump_pitch=None, bump_size=None, bump_interval=None) -> None:
    sys.path.insert(0, _HERE)
    import em_core  # not at the top: the geometry step runs inside OpenROAD

    parts = design.split("/")
    if len(parts) != 2 or not all(parts):
        raise SystemExit(f"--design must be platform/design, e.g. nangate45/gcd (got {design!r})")
    platform, name = parts
    if platform not in PLATFORMS:
        raise SystemExit(f"Platform {platform!r} is not set up (known: {sorted(PLATFORMS)})")
    spec = PLATFORMS[platform]
    if net not in spec["nets"]:
        raise SystemExit(f"Net {net!r} is not set up for {platform} (known: {sorted(spec['nets'])})")
    if not activity_scale > 0:
        raise SystemExit(f"--activity-scale must be above 0 (got {activity_scale})")
    em_core.refuse_protected(out_dir, "--out-dir")
    flow = os.getcwd()
    results = os.path.join(flow, "results", platform, name, tag)
    if not os.path.exists(os.path.join(results, "6_final.odb")):
        raise SystemExit(f"No routed design at {results}")
    if not os.path.exists(os.path.join(results, "6_final.sdc")):
        raise SystemExit(f"No clock constraints at {os.path.join(results, '6_final.sdc')}; power would be wrong without them")
    if supply not in SUPPLY_SUFFIX:
        raise SystemExit(f"--supply must be one of {sorted(SUPPLY_SUFFIX)} (got {supply!r})")
    _refuse_bump_args(supply, bump_pitch, bump_size, bump_interval)
    _refuse_other_run(em_core, out_dir, design, tag, net, activity_scale, supply, bump_pitch, bump_size, bump_interval)
    os.makedirs(out_dir, exist_ok=True)
    os.chmod(out_dir, 0o777)
    _clear_outputs(out_dir)
    activity_command = None
    if activity_scale != 1:
        activity_command = f"set_power_activity -input -activity {DEFAULT_ACTIVITY * activity_scale:.6g} -duty {DEFAULT_DUTY:g}"
    net_voltage = spec["nets"][net]
    vsrc = " -vsrc /out/vsrc.loc" if supply == "quad" else ""
    analyze = f"analyze_power_grid -net {net} -enable_em -em_outfile /out/em.rpt{vsrc}"
    write_spice = f"write_pg_spice -net {net}{vsrc} /tmp/pg.sp"
    supply_commands = []
    if supply != "design":
        supply_commands.append(
            f'set net [[ord::get_db_block] findNet {net}]; set bts [$net getBTerms]; foreach bt $bts {{odb::dbBTerm_destroy $bt}}; '
            f'puts "\\[em\\] removed [llength $bts] block pins of {net}"'
        )
    if supply == "bumps":
        supply_commands.append(f"set_pdnsim_source_settings -bump_dx {bump_pitch:g} -bump_dy {bump_pitch:g} -bump_size {bump_size:g}"
                               + ("" if bump_interval is None else f" -bump_interval {bump_interval}"))
    stub, may_fail = spec.get("stub_liberty", False), spec.get("solve_may_fail", False)
    if may_fail:
        # the brackets are escaped for Tcl, so the line it prints starts with EXPORT_FAILED
        write_spice = f'if {{[catch {{{write_spice}}} message]}} {{puts "\\[em\\] circuit export failed: $message"}}'
    with open(os.path.join(out_dir, "run.tcl"), "w") as f:
        f.write(_tcl(spec["lib"], stub, activity_command, net, net_voltage, supply_commands, analyze, write_spice))
    sources = "grep '^V' /tmp/pg.sp > /out/sources.txt"
    solve = f"python3 /code/em_solve.py --netlist /tmp/pg.sp --dbu {spec['dbu']} --out-dir /out > /out/solve.log 2>&1"
    if may_fail:
        # the failure is read back from the files by solve_failure and recorded in meta.json
        signs = "python3 /code/extract_em_segments.py --load-signs --netlist /tmp/pg.sp --out /out/load_signs.json >> /out/stub.log 2>&1"
        solve = f"{{ ! grep -qF '{EXPORT_FAILED}' /out/ir_report.txt && {sources} && {{ {signs}; {solve}; }}; true; }}"
    else:
        solve = f"{sources} && {solve}"
    # geometry reads the .odb from disk, so removing pins in memory leaves it unchanged
    script = (
        _OPENROAD + "$B -no_init -python -exit /code/extract_em_segments.py --geometry "
        f"--odb /design/6_final.odb --net {net} --out /out/geometry.json > /out/geometry.log 2>&1 && "
        + (f"python3 /code/extract_em_segments.py --make-vsrc --geometry-json /out/geometry.json --net-voltage {net_voltage:g} "
           "--out /out/vsrc.loc >> /out/geometry.log 2>&1 && " if supply == "quad" else "")
        + ("$B -no_init -python -exit /code/extract_em_segments.py --stub --odb /design/6_final.odb "
           f"--liberty /plat/{spec['lib']} --out /out/stub.lib --summary /out/stub.json > /out/stub.log 2>&1 && " if stub else "")
        + f"$B -no_init -exit /out/run.tcl > /out/ir_report.txt 2>&1 && {solve}"
    )
    cmd = [
        "docker", "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}", "-e", "PYTHONDONTWRITEBYTECODE=1",
        "-v", f"{results}:/design:ro", "-v", f"{os.path.join(flow, 'platforms', platform)}:/plat:ro",
        "-v", f"{_HERE}:/code:ro", "-v", f"{os.path.abspath(out_dir)}:/out", IMAGE, "bash", "-c", script,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600, stdin=subprocess.DEVNULL)
    wanted = ("em.rpt", "ir_report.txt", "geometry.json") + (() if may_fail else SOLVE_FILES) + (("stub.json",) if stub else ())
    needed = [os.path.join(out_dir, n) for n in wanted]
    if result.returncode != 0 or not all(os.path.exists(p) for p in needed):
        raise SystemExit(
            f"Extraction failed (exit {result.returncode}). Last lines of ir_report.txt:\n"
            f"{_tail(os.path.join(out_dir, 'ir_report.txt'))}\n"
            + (f"Last lines of stub.log:\n{_tail(os.path.join(out_dir, 'stub.log'))}\n" if stub else "")
            + f"Last lines of geometry.log:\n"
            f"{_tail(os.path.join(out_dir, 'geometry.log'))}\nLast lines of solve.log:\n"
            f"{_tail(os.path.join(out_dir, 'solve.log'))}\n{result.stderr[-500:]}"
        )
    pins_removed, vsrc_points = 0, None
    if supply != "design":
        with open(os.path.join(out_dir, "ir_report.txt")) as f:
            m = re.search(r"\[em\] removed (\d+) block pins", f.read())
        if not m:
            raise SystemExit(f"{out_dir}/ir_report.txt has no '[em] removed' line, so the pin removal did not run")
        pins_removed = int(m.group(1))
        if supply == "nopin" and pins_removed == 0:
            _clear_outputs(out_dir)
            if not os.listdir(out_dir):
                os.rmdir(out_dir)
            raise SystemExit(f"{design} has no {net} pin, so --supply nopin would repeat the design's own run; nothing was written. Use --supply design.")
    extra_meta = {}
    if stub:
        summary = em_core.read_json(os.path.join(out_dir, "stub.json"))
        extra_meta["cut_resistance_ohm"] = summary.pop("cut_resistance_ohm")
        extra_meta["stub_liberty"] = summary
    failure = solve_failure(out_dir) if may_fail else None
    if failure:
        for name in SOLVE_FILES:
            if os.path.exists(os.path.join(out_dir, name)):
                os.remove(os.path.join(out_dir, name))
        extra_meta["solve_failure"] = failure
        signs = os.path.join(out_dir, "load_signs.json")
        if os.path.exists(signs):
            extra_meta["load_signs"] = em_core.read_json(signs)
        print(f"[em] no circuit solve for this run: {failure}")
    bump_meta = {}
    if supply == "bumps":
        with open(os.path.join(out_dir, "ir_report.txt")) as f:
            reported = check_bump_lines(f.read(), bump_pitch, bump_size)
        if not reported["honoured"]:
            shown = "; ".join(f"x-pitch {r['x_pitch_um']} um, y-pitch {r['y_pitch_um']} um, size {r['size_um']} um" for r in reported["lines"])
            raise SystemExit(
                f"PDNSim did not report the requested bumps (pitch {bump_pitch:g} um, size {bump_size:g} um) on at least two "
                f"PSM-0073 lines; it reported {shown or 'no PSM-0073 line'}. No meta.json was written in {out_dir}."
            )
        bump_meta = {"bump_pitch_um": bump_pitch, "bump_size_um": bump_size, "bump_reported": reported}
        if bump_interval is not None:
            bump_meta["bump_interval"] = bump_interval
    if supply == "quad":
        with open(os.path.join(out_dir, "vsrc.loc")) as f:
            vsrc_points = [[float(v) for v in line.split(",")[:2]] for line in f if line.strip()]
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump({"design": design, "tag": tag, "net": net, "voltage": spec["voltage"], "dbu": spec["dbu"],
                   "supply": supply, "pins_removed": pins_removed, "vsrc_points_um": vsrc_points,
                   "supply_commands": supply_commands,
                   "tech_lef": os.path.join("platforms", platform, spec["tech_lef"]),
                   "net_type": "power" if net_voltage > 0 else "ground", "net_voltage": net_voltage,
                   "supply_voltage": spec["voltage"], "activity_scale": activity_scale,
                   "activity_command": activity_command, "solve": None if failure else "pg_spice", **bump_meta,
                   **({"pin_layer": spec["pin_layer"]} if "pin_layer" in spec else {}), **extra_meta}, f)
    print(f"[em] wrote {out_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--design", help="platform/design, e.g. nangate45/gcd")
    ap.add_argument("--tag", default="base")
    ap.add_argument("--net", default="VDD")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--activity-scale", type=float, default=1.0, help="multiply the input switching activity (default 1)")
    ap.add_argument("--supply", choices=sorted(SUPPLY_SUFFIX), default="design",
                    help="design (the design's own supply), nopin (its pins removed), quad (pins removed, four supply points) or "
                         "bumps (pins removed, given bump pitch and size)")
    ap.add_argument("--bump-pitch", type=float, default=None, help="bump pitch in um (--supply bumps only)")
    ap.add_argument("--bump-size", type=float, default=None, help="bump size in um (--supply bumps only)")
    ap.add_argument("--bump-interval", type=int, default=None, help="PDNSim's -bump_interval (--supply bumps only)")
    ap.add_argument("--geometry", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--make-vsrc", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--geometry-json", help=argparse.SUPPRESS)
    ap.add_argument("--net-voltage", type=float, help=argparse.SUPPRESS)
    ap.add_argument("--stub", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--liberty", help=argparse.SUPPRESS)
    ap.add_argument("--load-signs", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--netlist", help=argparse.SUPPRESS)
    ap.add_argument("--summary", help=argparse.SUPPRESS)
    ap.add_argument("--odb", help=argparse.SUPPRESS)
    ap.add_argument("--out", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.geometry:
        extract_geometry(args.odb, args.net, args.out)
        return
    if args.stub:
        write_stub(args.odb, args.liberty, args.out, args.summary)
        return
    if args.load_signs:
        write_load_signs(args.netlist, args.out)
        return
    if args.make_vsrc:
        write_vsrc(args.geometry_json, args.net_voltage, args.out)
        return
    if not args.design:
        ap.error("give --design")
    _refuse_bump_args(args.supply, args.bump_pitch, args.bump_size, args.bump_interval)
    out_dir = args.out_dir or default_out_dir(args.design, args.tag, args.net, args.activity_scale, args.supply, args.bump_pitch,
                                              args.bump_size, args.bump_interval)
    run_design(args.design, args.tag, args.net, out_dir, args.activity_scale, args.supply, args.bump_pitch, args.bump_size,
               args.bump_interval)


if __name__ == "__main__":
    sys.exit(main())
