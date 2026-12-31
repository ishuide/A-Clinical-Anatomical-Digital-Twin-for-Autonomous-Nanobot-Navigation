"""
Oracle tests for the geometry helpers in scripts/check_vmr_segmentation.py (closed-form shapes).
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "check_vmr_segmentation",
    Path(__file__).resolve().parent.parent / "scripts" / "check_vmr_segmentation.py",
)
cvs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cvs)


def _tilted_polygon(n: int, circum_r: float) -> np.ndarray:
    """Regular n-gon of circumradius circum_r in a plane tilted out of every axis, centred off-origin."""
    t = 2 * math.pi * np.arange(n) / n
    flat = np.column_stack([circum_r * np.cos(t), circum_r * np.sin(t), np.zeros(n)])
    a, b = math.radians(30), math.radians(50)
    rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    rz = np.array([[math.cos(b), -math.sin(b), 0], [math.sin(b), math.cos(b), 0], [0, 0, 1]])
    return flat @ (rz @ rx).T + np.array([7.0, -3.0, 11.0])


@pytest.mark.parametrize("n", [4, 6, 16])
def test_contour_radii_regular_polygon(n: int) -> None:
    mean_r, area_r = cvs.contour_radii(_tilted_polygon(n, 2.0))
    # Every vertex lies at the circumradius; n-gon area = (n/2) R^2 sin(2 pi / n).
    assert mean_r == pytest.approx(2.0, rel=1e-12)
    assert area_r == pytest.approx(math.sqrt(0.5 * n * 4.0 * math.sin(2 * math.pi / n) / math.pi), rel=1e-12)


def test_contour_radii_square_hand_values() -> None:
    # Square with vertices at distance 1 from its centre: side sqrt(2), area 2, area radius sqrt(2/pi).
    sq = np.array([[1.0, 0, 0], [0, 1.0, 0], [-1.0, 0, 0], [0, -1.0, 0]])
    mean_r, area_r = cvs.contour_radii(sq)
    assert mean_r == pytest.approx(1.0)
    assert area_r == pytest.approx(math.sqrt(2 / math.pi))


def test_distance_to_straight_tube_wall() -> None:
    centres = np.array([[0.0, 0, 0], [10.0, 0, 0]])
    radii = np.array([2.0, 2.0])
    # 4000 samples over 10 units: the nearest sample is at most 0.00125 off in x, an error below 2e-6.
    assert cvs.distance_to_tube_wall(np.array([5.0, 3.0, 0.0]), centres, radii) == pytest.approx(1.0, abs=1e-5)
    assert cvs.distance_to_tube_wall(np.array([5.0, 0.0, 0.5]), centres, radii) == pytest.approx(-1.5, abs=1e-5)
    # Beyond the end cap the nearest sample is the end centre: sqrt(3^2 + 4^2) - 2 = 3.
    assert cvs.distance_to_tube_wall(np.array([13.0, 4.0, 0.0]), centres, radii) == pytest.approx(3.0, abs=1e-9)


def test_distance_to_tapered_tube_wall() -> None:
    # The wall is the union of balls along the centreline: min over x of |p - c(x)| - r(x).
    # Radius tapers 4 -> 2 over x in [0, 10], so r(x) = 4 - 0.2 x. For p = (5, 5, 0) put u = x - 5:
    # d/du [sqrt(u^2 + 25) - 3 + 0.2 u] = 0 gives u = -1 / sqrt(0.96), so the minimum is
    # sqrt(25 + 1/0.96) - 3 - 0.2 / sqrt(0.96).
    centres = np.array([[0.0, 0, 0], [10.0, 0, 0]])
    d = cvs.distance_to_tube_wall(np.array([5.0, 5.0, 0.0]), centres, np.array([4.0, 2.0]))
    assert d == pytest.approx(math.sqrt(25 + 1 / 0.96) - 3 - 0.2 / math.sqrt(0.96), abs=1e-5)


def test_join_gap_and_median_spacing() -> None:
    first = np.array([[0.0, 0, 0], [1.0, 0, 0], [2.0, 0, 0]])
    second = np.array([[20.0, 0, 0], [21.0, 0, 0], [23.0, 0, 0]])
    gap, med = cvs.join_gap(first, second)
    assert gap == pytest.approx(18.0)
    assert med == pytest.approx(1.0)  # spacings 1, 1, 1, 2
