"""Optional moving-frame mechanics and a conservative compliant straight-vessel experiment.

All quantities SI. Translation is a common moving frame for both trees. The linear
area law is a synthetic sensitivity test, not an estimate of patient compliance.
"""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WallCycle:
    hz: float = 1.2
    excursion_m: float = 0.0
    compliance_per_pa: float = 0.0
    pressure_amplitude_pa: float = 0.0

    def __post_init__(self):
        if (
            not all(map(math.isfinite, vars(self).values()))
            or self.hz <= 0
            or min(self.compliance_per_pa, self.pressure_amplitude_pa) < 0
            or self.strain >= 1
        ):
            raise ValueError("Require positive frequency and area throughout the cycle")

    @property
    def strain(self):
        return self.compliance_per_pa * self.pressure_amplitude_pa

    def frame(self, t):
        w = math.tau * self.hz
        return (
            np.array([0.0, 0.0, self.excursion_m * math.sin(w * t)]),
            np.array([0.0, 0.0, self.excursion_m * w * math.cos(w * t)]),
        )

    def area(self, r0, t):
        w = math.tau * self.hz
        a0 = math.pi * r0**2
        return a0 * (1 + self.strain * math.sin(w * t)), a0 * self.strain * w * math.cos(w * t)

    def wall(self, centre, radial, t):
        shift, v = self.frame(t)
        a, da = self.area(1, t)
        k = math.sqrt(a / math.pi)
        return centre + shift + k * radial, v + k * radial * da / (2 * a)

    def flux(self, r0, x, t, inflow):
        # Integrated continuity along a uniform compliant tube.
        return inflow - x * self.area(r0, t)[1]

    def velocity(self, r0, x, r, t, inflow):
        a, da = self.area(r0, t)
        rho2 = math.pi * r * r / a
        # Integrate axisymmetric continuity for a parabolic axial profile.
        return np.array(
            [2 * self.flux(r0, x, t, inflow) * (1 - rho2) / a, da / a * r * (1 - 0.5 * rho2)]
        )


def transit(cycle, field, dt, r0=0.001, length=0.04, mean=0.025):
    """Midpoint integration of passive transport in wall-relative coordinates."""
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("positive step required")
    p = np.array([0.0, 0.4 * r0])
    t = 0.0
    rows = []

    def flow(p, t):
        return cycle.velocity(r0, *p, t, mean * math.pi * r0**2 * field.waveform_factor(t))

    while t < 10:
        shift, v = cycle.frame(t)
        a, _ = cycle.area(r0, t)
        radius = math.sqrt(a / math.pi)
        vel = flow(p, t)
        rows.append(
            dict(
                t=t,
                centre=shift.tolist(),
                radius=radius,
                pos=(shift + np.r_[p, 0]).tolist(),
                velocity=(v + np.r_[vel, 0]).tolist(),
                clearance=radius - abs(p[1]) - 5e-6,
            )
        )
        if p[0] >= length:
            break
        h = min(dt, 10 - t)
        step = h * flow(p + 0.5 * h * vel, t + 0.5 * h)
        if p[0] + step[0] >= length:
            frac = (length - p[0]) / step[0]
            p += step * frac
            p[0] = length
            t += h * frac
        else:
            p += step
            t += h
    return rows


class MovingTree:
    """Evaluate an existing rigid-tree simulation in a translating laboratory frame.

    Dynamics stay in vessel coordinates. A common translation preserves junctions,
    relative velocities and clearances. Radius compliance is restricted to transit().
    """

    def __init__(self, field, cycle):
        if cycle.strain:
            raise ValueError("Compliant forks require a coupled branch solver")
        self.field = field
        self.cycle = cycle

    def centreline(self, edge, t):
        return self.field.env.segments[edge].centerline + self.cycle.frame(t)[0]

    def evaluate(self, world_position, t):
        shift, velocity = self.cycle.frame(t)
        flow, pressure, geom = self.field.evaluate(world_position - shift, t)
        return dict(
            flow=flow + velocity,
            pressure=pressure,
            wall_velocity=velocity,
            centre=geom.centerline_point + shift,
            clearance=geom.wall_clearance,
        )
