"""
Input modes for the thermal model.

raw    the original five channels, unchanged (the default).
power  26 channels: the five scaled to [0, 1] per design, blurred copies of
       the four density channels, and the placement-based power estimate with
       its blurred copies. Same processing as variant V2P in
       power_input_eval.py (a test checks they match exactly).

The power estimate is made from the placement by
data_collection/extract_power_estimate.py and stored beside the features as
<name>_power_estimate.npz. It is never read from the temperature labels.
"""

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from thermal_dataset import ThermalDataset

INPUT_MODES = ("raw", "power")
BLUR_SIGMAS = (1.0, 2.0, 4.0, 8.0)
DENSITY_CHANNELS = (0, 1, 2, 3)


def in_channels(mode: str) -> int:
    if mode == "raw":
        return 5
    if mode == "power":
        return 5 + len(DENSITY_CHANNELS) * len(BLUR_SIGMAS) + 1 + len(BLUR_SIGMAS)
    raise ValueError(f"Unknown input mode: {mode!r} (expected one of {INPUT_MODES})")


def scale_each(x: np.ndarray) -> np.ndarray:
    """Min-max every channel of (C,H,W) on its own; a constant channel becomes zeros."""
    x64 = x.astype(np.float64)
    lo = x64.min(axis=(1, 2), keepdims=True)
    span = x64.max(axis=(1, 2), keepdims=True) - lo
    return np.where(span > 0, (x64 - lo) / np.where(span > 0, span, 1.0), 0.0).astype(np.float32)


def power_input(x: np.ndarray, power: np.ndarray) -> np.ndarray:
    """(5,H,W) raw features plus (H,W) power estimate -> (26,H,W)."""
    density_blurs = np.stack(
        [gaussian_filter(x[c].astype(np.float64), s) for c in DENSITY_CHANNELS for s in BLUR_SIGMAS]
    )
    power = power.astype(np.float32)
    power_maps = np.stack([power] + [gaussian_filter(power, s) for s in BLUR_SIGMAS])
    return np.concatenate([scale_each(x), scale_each(density_blurs), scale_each(power_maps)])


def power_path(features_path: str) -> str:
    suffix = "_features.npz"
    if not features_path.endswith(suffix):
        raise ValueError(f"Cannot infer the power estimate file from {features_path!r}; pass it explicitly")
    return features_path[: -len(suffix)] + "_power_estimate.npz"


def load_power_estimate(path: str) -> np.ndarray:
    try:
        with np.load(path) as d:
            return d["power_estimate"].astype(np.float32)
    except FileNotFoundError:
        raise SystemExit(
            f"Missing power estimate {path}. This model needs it; create it with "
            "data_collection/extract_power_estimate.py."
        )


class PowerThermalDataset(ThermalDataset):
    """ThermalDataset with `power` inputs. Flips inputs and target together,
    drawing random numbers in the same order as ThermalDataset."""

    def __init__(self, data_dir, augment: bool = False):
        super().__init__(data_dir, augment=False)
        self.flip = augment
        self._inputs = [None] * len(self.pairs)

    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        if self._inputs[idx] is None:
            estimate = load_power_estimate(power_path(self.pairs[idx][0]))
            self._inputs[idx] = torch.from_numpy(power_input(item["x"].numpy(), estimate))
        x, target = self._inputs[idx], item["thermal"]
        if self.flip:
            if torch.rand(1).item() > 0.5:
                x, target = torch.flip(x, dims=[2]), torch.flip(target, dims=[2])
            if torch.rand(1).item() > 0.5:
                x, target = torch.flip(x, dims=[1]), torch.flip(target, dims=[1])
        item["x"], item["thermal"] = x, target
        return item
