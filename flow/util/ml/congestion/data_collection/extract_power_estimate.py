"""
Make the placement-based power estimate that `--inputs power` models need.

It uses the same function and grid choice as the thermal label extractor, but
reads only the placed database: no HotSpot run and no temperatures. It is cell
area weighted by cell type, not a power analysis.

One design (inside Docker, under `openroad -python`):
  openroad -python extract_power_estimate.py \\
      --odb <3_place.odb> --out <name>_power_estimate.npz

Every design that already has features (run on the host, from flow/):
  python3 util/ml/congestion/data_collection/extract_power_estimate.py --backfill
"""

import argparse
import os
import subprocess
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

IMAGE = os.environ.get("OR_IMAGE", "openroad/orfs-ml:latest")
GRID = 64


def estimate_from_block(block) -> np.ndarray:
    from scipy.ndimage import zoom

    import extract_thermal_labels as ex

    die = block.getDieArea()
    dbu = block.getDbUnitsPerMicron()
    width = ex._dbu_to_m(die.xMax() - die.xMin(), dbu)
    height = ex._dbu_to_m(die.yMax() - die.yMin(), dbu)
    total_w = ex.POWER_DENSITY_W_PER_MM2 * width * height * 1e6
    hotspot_grid = ex._adaptive_hotspot_grid(width, height, GRID)
    power, _ = ex.build_power_grid(block, hotspot_grid, total_w)
    power = power.astype(np.float32)
    return zoom(power, GRID / hotspot_grid, order=1) if hotspot_grid < GRID else power


def extract_one(odb_path: str, out_path: str) -> None:
    import odb

    db = odb.dbDatabase.create()
    odb.read_db(db, odb_path)
    np.savez(out_path, power_estimate=estimate_from_block(db.getChip().getBlock()))
    print(f"[power] Saved {out_path}")


def odb_relpath(name: str) -> str:
    """'<platform>_<design>_<tag>' -> path of its placed database under results/."""
    platform, rest = name.split("_", 1)
    design, tag = rest.rsplit("_", 1)
    return f"{platform}/{design}/{tag}/3_place.odb"


def backfill(data_dir: str) -> None:
    flow = os.getcwd()
    names = sorted(f[: -len("_features.npz")] for f in os.listdir(data_dir) if f.endswith("_features.npz"))
    todo = [n for n in names if os.path.exists(os.path.join(flow, "results", odb_relpath(n)))]
    for name in sorted(set(names) - set(todo)):
        print(f"[power] skipped {name}: no placed database")
    script = (
        "B=$(command -v openroad || echo /OpenROAD-flow-scripts/tools/install/OpenROAD/bin/openroad); "
        "$B -no_init -python -exit /code/extract_power_estimate.py --batch " + " ".join(todo)
    )
    cmd = [
        "docker", "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}",
        "-e", "PYTHONDONTWRITEBYTECODE=1",
        "-v", f"{os.path.join(flow, 'results')}:/results:ro",
        "-v", f"{_HERE}:/code:ro",
        "-v", f"{os.path.abspath(data_dir)}:/data",
        IMAGE, "bash", "-c", script,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, stdin=subprocess.DEVNULL)
    missing = [n for n in todo if not os.path.exists(os.path.join(data_dir, f"{n}_power_estimate.npz"))]
    if result.returncode != 0 or missing:
        raise SystemExit(f"Backfill failed (missing {missing}):\n{result.stdout[-1500:]}\n{result.stderr[-1500:]}")
    print(f"[power] {len(todo)} power estimates in {data_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--odb", help="Placed database for one design")
    ap.add_argument("--out", help="Output .npz for one design")
    ap.add_argument("--backfill", action="store_true", help="Host mode: all designs with features")
    ap.add_argument("--batch", nargs="*", help=argparse.SUPPRESS)
    ap.add_argument("--data-dir", default="util/ml/congestion/data")
    args = ap.parse_args()
    if args.backfill:
        backfill(args.data_dir)
    elif args.batch is not None:
        for name in args.batch:
            extract_one(f"/results/{odb_relpath(name)}", f"/data/{name}_power_estimate.npz")
    elif args.odb and args.out:
        extract_one(args.odb, args.out)
    else:
        ap.error("give --backfill, or both --odb and --out")


if __name__ == "__main__":
    main()
