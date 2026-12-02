"""
Collect what the electromigration ranking needs for one routed design:
  em.rpt          current in every power-grid resistor (PDNSim, analyze_power_grid -enable_em)
  ir_report.txt   PDNSim's own summary (total power, supply voltage); power is computed with the design's
                  clock constraints (6_final.sdc) and default switching activity
  power_report.txt  report_power with 9 digits; its Total row is what the current is computed from
  geometry.json   power wire rectangles, via cuts and the net's own block pins (shapes) from the routed database

From flow/ (needs Docker; reads results/ and platforms/ read-only):
  python3 util/ml/congestion/reliability/extract_em_segments.py --design nangate45/gcd

Output goes to util/ml/congestion/experiments/em/<platform>_<design>_<tag>[_<NET>][_act<scale>]/ (the net
suffix is left off for VDD, the scale suffix for 1). --net VSS analyses the ground grid; --activity-scale S
multiplies the input switching activity of the power report by S (default 0.1, duty 0.5). A directory that holds a
different run is never overwritten.
Only nangate45 is set up: its technology file gives metal thickness.
"""

import argparse
import json
import os
import subprocess
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
IMAGE = os.environ.get("OR_IMAGE", "openroad/orfs-ml:latest")
PLATFORMS = {
    "nangate45": {
        "lib": "lib/NangateOpenCellLibrary_typical.lib",
        "tech_lef": "lef/NangateOpenCellLibrary.tech.lef",
        "voltage": 1.1,
        "nets": {"VDD": 1.1, "VSS": 0.0},
    }
}
DEFAULT_ACTIVITY = 0.1
DEFAULT_DUTY = 0.5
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


def _tail(path: str, n: int = 8) -> str:
    if not os.path.exists(path):
        return f"({path} was not written)"
    with open(path) as f:
        return "".join(f.readlines()[-n:]).rstrip()


def default_out_dir(design: str, tag: str, net: str, scale: float) -> str:
    name = design.replace("/", "_") + f"_{tag}" + ("" if net == "VDD" else f"_{net}") + ("" if scale == 1 else f"_act{scale:g}")
    return os.path.join("util", "ml", "congestion", "experiments", "em", name)


def _refuse_other_run(em_core, out_dir: str, design: str, tag: str, net: str, scale: float) -> None:
    path = os.path.join(out_dir, "meta.json")
    if not os.path.exists(path):
        return
    old = em_core.read_json(path)
    held = (old.get("design"), old.get("tag"), old.get("net", "VDD"), old.get("activity_scale", 1.0))
    if held != (design, tag, net, scale):
        raise SystemExit(
            f"{out_dir} holds {held[0]} {held[1]} net {held[2]} activity scale {held[3]:g}; this run is {design} {tag} "
            f"net {net} activity scale {scale:g}. Give --out-dir for a new directory; nothing was changed."
        )


def run_design(design: str, tag: str, net: str, out_dir: str, activity_scale: float = 1.0) -> None:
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
    _refuse_other_run(em_core, out_dir, design, tag, net, activity_scale)
    os.makedirs(out_dir, exist_ok=True)
    os.chmod(out_dir, 0o777)
    for stale in ("em.rpt", "ir_report.txt", "power_report.txt", "geometry.json", "geometry.log", "meta.json", "ranking.json", "report.html", "run.tcl"):
        if os.path.exists(os.path.join(out_dir, stale)):
            os.remove(os.path.join(out_dir, stale))
    activity_command = None
    if activity_scale != 1:
        activity_command = f"set_power_activity -input -activity {DEFAULT_ACTIVITY * activity_scale:.6g} -duty {DEFAULT_DUTY:g}"
    net_voltage = spec["nets"][net]
    with open(os.path.join(out_dir, "run.tcl"), "w") as f:
        f.write(
            f"read_liberty /plat/{spec['lib']}\nread_db /design/6_final.odb\nread_spef /design/6_final.spef\n"
            "read_sdc /design/6_final.sdc\n"
            + (f"{activity_command}\n" if activity_command else "")
            + "report_power -digits 9 > /out/power_report.txt\n"
            # PDNSim ignores a voltage set on the ground net (it reports 0 V either way), so none is written for it
            + (f"set_pdnsim_net_voltage -net {net} -voltage {net_voltage}\n" if net_voltage > 0 else "")
            + f"analyze_power_grid -net {net} -enable_em -em_outfile /out/em.rpt\nexit\n"
        )
    script = (
        _OPENROAD + "$B -no_init -exit /out/run.tcl > /out/ir_report.txt 2>&1 && "
        "$B -no_init -python -exit /code/extract_em_segments.py --geometry "
        f"--odb /design/6_final.odb --net {net} --out /out/geometry.json > /out/geometry.log 2>&1"
    )
    cmd = [
        "docker", "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}", "-e", "PYTHONDONTWRITEBYTECODE=1",
        "-v", f"{results}:/design:ro", "-v", f"{os.path.join(flow, 'platforms', platform)}:/plat:ro",
        "-v", f"{_HERE}:/code:ro", "-v", f"{os.path.abspath(out_dir)}:/out", IMAGE, "bash", "-c", script,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600, stdin=subprocess.DEVNULL)
    needed = [os.path.join(out_dir, n) for n in ("em.rpt", "ir_report.txt", "geometry.json")]
    if result.returncode != 0 or not all(os.path.exists(p) for p in needed):
        raise SystemExit(
            f"Extraction failed (exit {result.returncode}). Last lines of ir_report.txt:\n"
            f"{_tail(os.path.join(out_dir, 'ir_report.txt'))}\nLast lines of geometry.log:\n"
            f"{_tail(os.path.join(out_dir, 'geometry.log'))}\n{result.stderr[-500:]}"
        )
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump({"design": design, "tag": tag, "net": net, "voltage": spec["voltage"],
                   "tech_lef": os.path.join("platforms", platform, spec["tech_lef"]),
                   "net_type": "power" if net_voltage > 0 else "ground", "net_voltage": net_voltage,
                   "supply_voltage": spec["voltage"], "activity_scale": activity_scale,
                   "activity_command": activity_command}, f)
    print(f"[em] wrote {out_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--design", help="platform/design, e.g. nangate45/gcd")
    ap.add_argument("--tag", default="base")
    ap.add_argument("--net", default="VDD")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--activity-scale", type=float, default=1.0, help="multiply the input switching activity (default 1)")
    ap.add_argument("--geometry", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--odb", help=argparse.SUPPRESS)
    ap.add_argument("--out", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.geometry:
        extract_geometry(args.odb, args.net, args.out)
        return
    if not args.design:
        ap.error("give --design")
    out_dir = args.out_dir or default_out_dir(args.design, args.tag, args.net, args.activity_scale)
    run_design(args.design, args.tag, args.net, out_dir, args.activity_scale)


if __name__ == "__main__":
    sys.exit(main())
