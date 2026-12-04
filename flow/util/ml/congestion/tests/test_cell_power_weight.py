import gzip
import importlib
import os
import re
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "data_collection"))

import extract_thermal_labels as thermal  # noqa: E402

# extract_irdrop_labels imports openroad at module level, which the host lacks.
_stub = types.ModuleType("openroad")
_stub.Design = _stub.Tech = None
with mock.patch.dict(sys.modules, {"openroad": _stub}):
    irdrop = importlib.import_module("extract_irdrop_labels")

PLATFORMS = Path(_HERE).parents[3] / "platforms"
TYPICAL_LIBS = {
    "asap7": "lib/NLDM/asap7sc7p5t_*_TT_*.lib*",
    "nangate45": "lib/NangateOpenCellLibrary_typical.lib",
    "sky130hd": "lib/sky130_fd_sc_hd__tt_*.lib",
    "sky130hs": "lib/sky130_fd_sc_hs__tt_*.lib",
    "gf180": "lib/gf180mcu_fd_sc_*__tt_*.lib.gz",
    "ihp-sg13g2": "lib/sg13g2_stdcell_typ_*.lib",
}

# The name tokens as they were before the 2026-12-03 fix. Never edit these.
OLD_CLOCK = (
    "clkbuf", "ckbuf", "clkinv", "ckinv", "icg", "clkgate", "ckgate", "clkdly",
    "clkand", "clkor", "clkmux",
)
OLD_SEQUENTIAL = (
    "dff", "sdff", "latch", "dlxtp", "dfxtp", "dlrtp", "dfrtp", "dfstp", "sdlxtp",
    "sdfxtp",
)

_CELL = re.compile(r'^\s*cell\s*\(\s*"?([^")\s]+)"?\s*\)', re.M)
_STORAGE = re.compile(r"^\s*(?:ff|ff_bank|latch|latch_bank)\s*\(", re.M)
_CLOCK_GATE = re.compile(r"^\s*clock_gating_integrated_cell\s*:", re.M)


def old_weight(name: str) -> float:
    name = name.lower()
    if any(tok in name for tok in OLD_CLOCK):
        return 5.0
    if any(tok in name for tok in OLD_SEQUENTIAL):
        return 3.0
    return 1.0


def liberty_cells(path: Path):
    """Yields (cell name, is flip-flop or latch, is clock gate)."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        parts = _CELL.split(f.read())
    for name, body in zip(parts[1::2], parts[2::2]):
        yield name, bool(_STORAGE.search(body)), bool(_CLOCK_GATE.search(body))


class TestCellPowerWeight(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cells = {}
        for platform, pattern in TYPICAL_LIBS.items():
            paths = sorted((PLATFORMS / platform).glob(pattern))
            found = [cell for path in paths for cell in liberty_cells(path)]
            if not any(storage for _, storage, _ in found):
                raise RuntimeError(f"No flip-flops or latches read for {platform}")
            for name, storage, gate in found:
                old = cls.cells.get((platform, name), (False, False))
                cls.cells[(platform, name)] = (old[0] or storage, old[1] or gate)

    def failures(self, bad):
        return [
            f"{platform}:{name}"
            for (platform, name), (storage, gate) in sorted(self.cells.items())
            if bad(name, storage, gate)
        ]

    def test_a_weight_only_changes_by_rising_from_one_on_a_marked_cell(self):
        def bad(name, storage, gate):
            new, old = thermal._cell_power_weight(name, False), old_weight(name)
            return new != old and not (old == 1.0 and (storage or gate))

        self.assertEqual(self.failures(bad), [])

    def test_every_flip_flop_latch_and_clock_gate_is_weighted(self):
        def bad(name, storage, gate):
            new = thermal._cell_power_weight(name, False)
            return (gate and new != 5.0) or (storage and new < 3.0)

        self.assertEqual(self.failures(bad), [])

    def test_no_unmarked_cell_gains_weight(self):
        def bad(name, storage, gate):
            return not (storage or gate) and thermal._cell_power_weight(name, False) > old_weight(name)

        self.assertEqual(self.failures(bad), [])

    def test_thermal_and_irdrop_copies_agree(self):
        def bad(name, storage, gate):
            return any(
                thermal._cell_power_weight(name, block) != irdrop._cell_power_weight(name, block)
                for block in (False, True)
            )

        self.assertEqual(self.failures(bad), [])


if __name__ == "__main__":
    unittest.main()
