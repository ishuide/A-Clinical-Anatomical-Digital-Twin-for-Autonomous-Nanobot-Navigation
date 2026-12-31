"""Oracle tests for the SimVascular VMR cohort importer's contour clean-up."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

_SPEC = importlib.util.spec_from_file_location(
    "import_vmr_cohort", Path(__file__).resolve().parent.parent / "scripts" / "import_vmr_cohort.py"
)
assert _SPEC is not None and _SPEC.loader is not None
importer = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = importer  # dataclasses resolve their module via sys.modules
_SPEC.loader.exec_module(importer)


def test_spike_contour_is_removed() -> None:
    # Straight line along x at 1 mm spacing, with contour 3 moved 90 mm off-axis and back.
    pts = np.array([[i * 1e-3, 0.0, 0.0] for i in range(8)])
    pts[3] = [3e-3, 90e-3, 0.0]
    rads = np.arange(8, dtype=float)
    out_p, out_r = importer._drop_spike_contours(pts, rads)
    assert out_r.tolist() == [0, 1, 2, 4, 5, 6, 7]
    assert len(out_p) == 7
    assert np.allclose(out_p[:, 1], 0.0)


def test_evenly_spaced_and_bent_lines_are_untouched() -> None:
    straight = np.array([[i * 2e-3, 0.0, 0.0] for i in range(10)])
    # A right-angle bend: gaps stay 2 mm, so nothing is a spike.
    bend = np.array([[i * 2e-3, 0.0, 0.0] for i in range(5)] + [[8e-3, j * 2e-3, 0.0] for j in range(1, 6)])
    for pts in (straight, bend):
        rads = np.ones(len(pts))
        out_p, out_r = importer._drop_spike_contours(pts, rads)
        assert np.array_equal(out_p, pts)
        assert np.array_equal(out_r, rads)


def test_single_long_gap_is_not_a_spike() -> None:
    # One long forward gap (no return) must be kept: only out-and-back jumps are stray contours.
    pts = np.array([[0.0, 0, 0], [1e-3, 0, 0], [2e-3, 0, 0], [50e-3, 0, 0], [51e-3, 0, 0], [52e-3, 0, 0]])
    out_p, _ = importer._drop_spike_contours(pts, np.ones(6))
    assert np.array_equal(out_p, pts)
