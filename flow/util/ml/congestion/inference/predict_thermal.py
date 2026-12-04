"""
Thermal prediction inference — run a trained U-Net on a placed design.

The model predicts a per-sample normalised thermal heatmap [0, 1] where 1 is
the hottest point in that specific design. Normalisation is per-sample (not
global), so no external norm JSON is needed.

Two usage modes:

  1. From pre-extracted feature file (no OpenROAD needed):
       python3 util/ml/congestion/inference/predict_thermal.py \\
           --features   util/ml/congestion/data/<label>_features.npz \\
           --checkpoint util/ml/congestion/checkpoints/thermal_best.pt \\
           --out        predicted_thermal.npz

  2. From a placed ODB (requires openroad/orfs-ml:latest and extracts features
     automatically via docker_shell):
       python3 util/ml/congestion/inference/predict_thermal.py \\
           --odb        /work/results/<platform>/<design>/<tag>/3_place.odb \\
           --checkpoint util/ml/congestion/checkpoints/thermal_best.pt \\
           --out        predicted_thermal.npz

Output (.npz):
  thermal_pred_norm  (64, 64) float32  relative hotspot map [0, 1]

Run from flow/ directory.
"""

import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "models"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "training"))

from thermal_dataset import BLUR_SIGMA
from thermal_arch import ARCH_CHOICES, load_thermal_model, thermal_heatmap
from thermal_inputs import load_power_estimate, power_input, power_path


def _parse_args():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--features", help="Pre-extracted *_features.npz from extract_features.py"
    )
    group.add_argument(
        "--odb", help="Placed ODB (3_place.odb) — features extracted automatically"
    )

    ap.add_argument(
        "--checkpoint", required=True, help="Path to thermal_best.pt checkpoint"
    )
    ap.add_argument(
        "--out", required=True, help="Output .npz path for predicted thermal map"
    )
    ap.add_argument(
        "--arch",
        choices=ARCH_CHOICES,
        default=None,
        help="Thermal model architecture (default: resolved from the checkpoint's sidecar, else unet)",
    )
    ap.add_argument(
        "--base-features",
        type=int,
        default=None,
        help="base_features used when training (default: resolved from the checkpoint's sidecar, else 32)",
    )
    ap.add_argument(
        "--power",
        default=None,
        help="Power estimate .npz, for models trained with --inputs power "
        "(default: found beside --features, or made from --odb)",
    )
    ap.add_argument(
        "--grid",
        type=int,
        default=64,
        help="Grid size (must match training, default 64)",
    )
    return ap.parse_args()


def _extract_features_from_odb(odb_path: str, grid: int) -> str:
    """Run extract_features.py inside docker_shell and return path to temp npz."""
    tmp = tempfile.mktemp(suffix="_features.npz")
    cont_out = f"/work/{os.path.basename(tmp)}"
    feat_script = "/work/util/ml/congestion/data_collection/extract_features.py"

    cmd = [
        "util/docker_shell",
        "openroad",
        "-python",
        feat_script,
        "--odb",
        odb_path,
        "--out",
        cont_out,
        "--grid",
        str(grid),
    ]
    print(f"[predict] Extracting features from {odb_path} ...")
    result = subprocess.run(cmd, capture_output=False, stdin=subprocess.DEVNULL)
    if result.returncode != 0:
        raise RuntimeError(
            "Feature extraction failed. Make sure you have OR_IMAGE set or "
            "that the ODB path is accessible inside the container."
        )
    # docker_shell mounts flow/ as /work, so the file is at flow/<basename>
    host_out = os.path.basename(tmp)
    if not os.path.exists(host_out):
        raise RuntimeError(f"Feature file not found at {host_out} after extraction.")
    return host_out


def _extract_power_from_odb(odb_path: str) -> str:
    """Run extract_power_estimate.py inside docker_shell and return path to temp npz."""
    name = os.path.basename(tempfile.mktemp(suffix="_power_estimate.npz"))
    cmd = [
        "util/docker_shell",
        "openroad",
        "-python",
        "/work/util/ml/congestion/data_collection/extract_power_estimate.py",
        "--odb",
        odb_path,
        "--out",
        f"/work/{name}",
    ]
    result = subprocess.run(cmd, capture_output=False, stdin=subprocess.DEVNULL)
    if result.returncode != 0 or not os.path.exists(name):
        raise RuntimeError(f"Power estimate extraction from {odb_path} failed.")
    return name


def load_features(features_path: str) -> torch.Tensor:
    """Load *_features.npz and return a (1, 5, H, W) tensor.

    Channels match ThermalDataset: the four extracted density maps plus a
    Gaussian-blurred, max-normalised copy of cell_density (the pre-diffused
    channel the thermal model was trained with).
    """
    npz = np.load(features_path)
    cell = npz["cell_density"].astype(np.float32)
    blurred = gaussian_filter(cell, sigma=BLUR_SIGMA)
    b_max = blurred.max()
    blurred = blurred / b_max if b_max > 0 else blurred
    x = np.stack(
        [
            cell,
            npz["macro_density"],
            npz["pin_density"],
            npz["fanout_density"],
            blurred,
        ]
    ).astype(np.float32)
    return torch.from_numpy(x).unsqueeze(0)  # (1, 5, H, W)


def check_power_argument(inputs: str, features: str | None, power: str | None) -> None:
    """Catch an unused or obviously mismatched --power. Files carry no design
    identity, so only the standard file names can be compared."""
    if power is None:
        return
    if inputs != "power":
        raise SystemExit("--power was given, but this model does not use a power estimate.")
    feature_suffix, power_suffix = "_features.npz", "_power_estimate.npz"
    if features and features.endswith(feature_suffix) and power.endswith(power_suffix):
        design = os.path.basename(features)[: -len(feature_suffix)]
        other = os.path.basename(power)[: -len(power_suffix)]
        if design != other:
            raise SystemExit(f"--power is for {other!r} but --features is for {design!r}.")


def predict(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, resolved = load_thermal_model(
        args.checkpoint, device, arch=args.arch, base_features=args.base_features
    )
    print(f"[predict] Loaded checkpoint: {args.checkpoint}  (arch={resolved['arch']})")

    check_power_argument(resolved["inputs"], args.features, args.power)
    if resolved["inputs"] == "power" and args.grid != 64:
        raise SystemExit("Models with power inputs support only --grid 64.")

    temporary = []
    try:
        if args.features:
            feat_path = args.features
        else:
            feat_path = _extract_features_from_odb(args.odb, args.grid)
            temporary.append(feat_path)

        x = load_features(feat_path)
        if resolved["inputs"] == "power":
            if args.power:
                estimate_path = args.power
            elif args.odb:
                estimate_path = _extract_power_from_odb(args.odb)
                temporary.append(estimate_path)
            else:
                estimate_path = power_path(feat_path)
            print(f"[predict] Power estimate: {estimate_path}")
            x = torch.from_numpy(power_input(x[0].numpy(), load_power_estimate(estimate_path))).unsqueeze(0)
    finally:
        for path in temporary:
            if os.path.exists(path):
                os.remove(path)
    x = x.to(device)

    with torch.no_grad():
        out = thermal_heatmap(model, x)
    # Per-sample normalised output [0, 1]: 1 = predicted hottest point in design.
    thermal_norm = out[0, 0].cpu().numpy().astype(np.float32)

    print(
        f"[predict] Relative hotspot map: "
        f"min={thermal_norm.min():.3f}  max={thermal_norm.max():.3f}  "
        f"mean={thermal_norm.mean():.3f}"
    )

    np.savez(args.out, thermal_pred_norm=thermal_norm)
    print(f"[predict] Saved → {args.out}")


if __name__ == "__main__":
    predict(_parse_args())
