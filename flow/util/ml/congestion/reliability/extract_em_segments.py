"""
Collect what the electromigration ranking needs for one routed design:
  em.rpt          current in every power-grid resistor (PDNSim, analyze_power_grid -enable_em)
  ir_report.txt   PDNSim's own summary (total power, supply voltage); power is computed with the design's
                  clock constraints (6_final.sdc) and default switching activity
  geometry.json   power wire rectangles and via cuts from the routed database

From flow/ (needs Docker; reads results/ and platforms/ read-only):
  python3 util/ml/congestion/reliability/extract_em_segments.py --design nangate45/gcd

Output goes to util/ml/congestion/experiments/em/<platform>_<design>_<tag>/.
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
    }
}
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
    for swire in block.findNet(net_name).getSWires():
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
    with open(out_path, "w") as f:
        json.dump({"die": [die.xMin() / dbu, die.yMin() / dbu, die.xMax() / dbu, die.yMax() / dbu],
                   "net": net_name, "wires": wires, "vias": vias}, f)
    print(f"[em] geometry: {len(wires)} wire shapes, {len(vias)} vias -> {out_path}")


def _tail(path: str, n: int = 8) -> str:
    if not os.path.exists(path):
        return f"({path} was not written)"
    with open(path) as f:
        return "".join(f.readlines()[-n:]).rstrip()


def run_design(design: str, tag: str, net: str, out_dir: str) -> None:
    parts = design.split("/")
    if len(parts) != 2 or not all(parts):
        raise SystemExit(f"--design must be platform/design, e.g. nangate45/gcd (got {design!r})")
    platform, name = parts
    if platform not in PLATFORMS:
        raise SystemExit(f"Platform {platform!r} is not set up (known: {sorted(PLATFORMS)})")
    spec = PLATFORMS[platform]
    flow = os.getcwd()
    results = os.path.join(flow, "results", platform, name, tag)
    if not os.path.exists(os.path.join(results, "6_final.odb")):
        raise SystemExit(f"No routed design at {results}")
    if not os.path.exists(os.path.join(results, "6_final.sdc")):
        raise SystemExit(f"No clock constraints at {os.path.join(results, '6_final.sdc')}; power would be wrong without them")
    os.makedirs(out_dir, exist_ok=True)
    os.chmod(out_dir, 0o777)
    for stale in ("em.rpt", "ir_report.txt", "geometry.json", "geometry.log", "meta.json", "ranking.json", "report.html", "run.tcl"):
        if os.path.exists(os.path.join(out_dir, stale)):
            os.remove(os.path.join(out_dir, stale))
    with open(os.path.join(out_dir, "run.tcl"), "w") as f:
        f.write(
            f"read_liberty /plat/{spec['lib']}\nread_db /design/6_final.odb\nread_spef /design/6_final.spef\n"
            "read_sdc /design/6_final.sdc\n"
            f"set_pdnsim_net_voltage -net {net} -voltage {spec['voltage']}\n"
            f"analyze_power_grid -net {net} -enable_em -em_outfile /out/em.rpt\nexit\n"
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
                   "tech_lef": os.path.join("platforms", platform, spec["tech_lef"])}, f)
    print(f"[em] wrote {out_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--design", help="platform/design, e.g. nangate45/gcd")
    ap.add_argument("--tag", default="base")
    ap.add_argument("--net", default="VDD")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--geometry", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--odb", help=argparse.SUPPRESS)
    ap.add_argument("--out", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.geometry:
        extract_geometry(args.odb, args.net, args.out)
        return
    if not args.design:
        ap.error("give --design")
    out_dir = args.out_dir or os.path.join(
        "util", "ml", "congestion", "experiments", "em", args.design.replace("/", "_") + f"_{args.tag}"
    )
    run_design(args.design, args.tag, args.net, out_dir)


if __name__ == "__main__":
    sys.exit(main())
